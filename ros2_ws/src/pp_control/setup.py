from setuptools import find_packages, setup

setup(
    name='pp_control', version='0.1.0', packages=find_packages(),
    data_files=[('share/ament_index/resource_index/packages', ['resource/pp_control']),
                ('share/pp_control', ['package.xml'])],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='PP Team', maintainer_email='pp-team@example.com',
    description='Minimal control and CARLA adapter', license='TODO',
    entry_points={'console_scripts': [
        'controller = pp_control.controller:main',
        'carla_bridge = pp_control.bridge:main',
        'demo_planner = pp_control.demo_planner:main',
        'run_demo = pp_control.run_demo:main',
    ]},
)
