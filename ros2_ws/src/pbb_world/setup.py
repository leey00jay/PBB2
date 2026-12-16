from setuptools import setup

setup(
    name='pbb_world',
    version='0.1.0',
    packages=['pbb_world'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/pbb_world']),
        ('share/pbb_world', ['package.xml']),
    ],
    entry_points={'console_scripts': [
        'bridge = pbb_world.bridge:main',
        'hud = pbb_world.hud:main',
    ]},
)
