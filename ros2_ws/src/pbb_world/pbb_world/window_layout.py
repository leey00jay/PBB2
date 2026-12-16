"""작업영역 왼쪽은 PBB demo, 오른쪽은 CarlaUE4. X11 오류는 시연과 분리한다."""
import ctypes as C
import os
import subprocess
import sys
import threading
import time


def layout(x, y, width, height):
    """각 절반에 들어가는 가장 큰 16:9 영상과 제목 표시줄을 가운데 맞춘다."""
    half = width // 2
    title = 40
    scale = min(half // 16, (height - title) // 9)
    if scale < 1:
        raise ValueError('작업영역이 너무 작음')
    w, h = 16 * scale, 9 * scale
    left = x + (half - w) // 2
    top = y + (height - h - title) // 2
    return (left, top, left + half, top), (w, h)


def _query(*args, timeout=2):
    # X 서버가 응답하지 않거나 Xlib가 프로세스를 종료해도 launcher는 계속 실행한다.
    result = subprocess.run([sys.executable, '-S', __file__, *map(str, args)],
                            capture_output=True, timeout=timeout, check=True)
    return result.stdout.strip()


def detect():
    if not os.environ.get('DISPLAY'):
        return None
    try:
        return layout(*map(int, _query().split()))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        print('작업영역을 읽지 못해 기존 창 설정을 사용합니다.', flush=True)
        return None


def _move_when_visible(server, position, size):
    end = time.monotonic() + 60
    try:
        while server.poll() is None:
            now = time.monotonic()
            if now >= end:
                print('CARLA 창을 찾지 못해 위치를 유지합니다.', flush=True)
                return
            if _query(server.pid, *position, *size, timeout=min(2, end - now)) == b'1':
                return
            time.sleep(max(0, min(now + .5, end) - time.monotonic()))
    except (OSError, subprocess.SubprocessError):
        print('CARLA 창 위치를 바꿀 수 없습니다.', flush=True)


def move_async(server, position, size):
    try:
        threading.Thread(target=_move_when_visible, args=(server, position, size), daemon=True).start()
    except RuntimeError:
        print('CARLA 창 위치를 바꿀 수 없습니다.', flush=True)


# 아래 Xlib 호출은 짧게 실행되는 자식 프로세스에서만 한다.
Display, Window, Int, UInt = C.c_void_p, C.c_ulong, C.c_int, C.c_uint
Ptr = C.POINTER


def _library():
    lib = C.CDLL('libX11.so.6')
    lib.XOpenDisplay.argtypes = [C.c_char_p]
    lib.XOpenDisplay.restype = Display
    lib.XCloseDisplay.argtypes = [Display]
    lib.XDefaultRootWindow.argtypes = [Display]
    lib.XDefaultRootWindow.restype = Window
    lib.XDefaultScreen.argtypes = [Display]
    lib.XDisplayWidth.argtypes = lib.XDisplayHeight.argtypes = [Display, Int]
    lib.XInternAtom.argtypes = [Display, C.c_char_p, Int]
    lib.XInternAtom.restype = Window
    lib.XGetWindowProperty.argtypes = [Display, Window, Window, C.c_long, C.c_long, Int, Window,
                                       Ptr(Window), Ptr(Int), Ptr(Window), Ptr(Window), Ptr(Display)]
    lib.XQueryTree.argtypes = [Display, Window, Ptr(Window), Ptr(Window), Ptr(Ptr(Window)), Ptr(UInt)]
    lib.XFetchName.argtypes = [Display, Window, Ptr(C.c_char_p)]
    lib.XFree.argtypes = [Display]
    lib.XMoveResizeWindow.argtypes = [Display, Window, Int, Int, UInt, UInt]
    lib.XSync.argtypes = [Display, Int]
    return lib


def _property(lib, d, win, name):
    atom = lib.XInternAtom(d, name, True)
    if not atom:
        return []
    kind, bits, count, remaining, data = Window(), Int(), Window(), Window(), Display()
    try:
        status = lib.XGetWindowProperty(d, win, atom, 0, 4096, False, 0, C.byref(kind), C.byref(bits),
                                        C.byref(count), C.byref(remaining), C.byref(data))
        if status or not data:
            return []
        if bits.value == 32:  # Xlib의 32비트 속성은 long 배열로 돌아온다.
            return C.cast(data, Ptr(C.c_ulong))[:count.value]
        if bits.value == 8:
            return C.string_at(data, count.value)
        return []
    finally:
        if data:
            lib.XFree(data)


def _workarea(lib, d, root):
    areas = _property(lib, d, root, b'_NET_WORKAREA')
    desktop = _property(lib, d, root, b'_NET_CURRENT_DESKTOP') or [0]
    i = 4 * desktop[0]
    if len(areas) >= i + 4:
        x, y, w, h = areas[i:i+4]
        if w > 0 and h > 0:
            return Int(x).value, Int(y).value, w, h
    screen = lib.XDefaultScreen(d)
    return 0, 0, lib.XDisplayWidth(d, screen), lib.XDisplayHeight(d, screen)


def _windows(lib, d, root):
    clients = (_property(lib, d, root, b'_NET_CLIENT_LIST_STACKING')
               or _property(lib, d, root, b'_NET_CLIENT_LIST'))
    if clients:
        yield from reversed(clients)
        return
    # 창 목록 속성을 지원하지 않는 환경에서는 루트부터 자식 창을 확인한다.
    pending = [root]
    while pending:
        win = pending.pop()
        if win != root:
            yield win
        base, parent, children, count = Window(), Window(), Ptr(Window)(), UInt()
        if lib.XQueryTree(d, win, C.byref(base), C.byref(parent), C.byref(children), C.byref(count)) and children:
            try:
                pending.extend(children[:count.value])
            finally:
                lib.XFree(children)


def _move(lib, d, root, pid, x, y, width, height):
    for win in _windows(lib, d, root):
        title = _property(lib, d, win, b'_NET_WM_NAME')
        if not title:
            name = C.c_char_p()
            if lib.XFetchName(d, win, C.byref(name)) and name:
                title = name.value
                lib.XFree(name)
        if not title or b'CarlaUE4' not in title:
            continue
        owner = _property(lib, d, win, b'_NET_WM_PID')
        if owner and owner[0] != pid:
            continue
        if not lib.XMoveResizeWindow(d, win, x, y, width, height):
            raise OSError('XMoveResizeWindow')
        lib.XSync(d, False)
        return 1
    return 0


if __name__ == '__main__':
    lib = _library()
    display = lib.XOpenDisplay(None)
    if not display:
        sys.exit(1)
    try:
        root = lib.XDefaultRootWindow(display)
        if len(sys.argv) == 1:
            print(*_workarea(lib, display, root))
        else:
            print(_move(lib, display, root, *map(int, sys.argv[1:])))
    finally:
        lib.XCloseDisplay(display)
