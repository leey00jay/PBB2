from setuptools import find_packages, setup

setup(
    name='pbb_control', version='0.2.0', packages=find_packages(),
    data_files=[('share/ament_index/resource_index/packages', ['resource/pbb_control']),
                ('share/pbb_control', ['package.xml'])],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='PP Team', maintainer_email='pp-team@example.com',
    description='Path and speed control for the Town10HD demo', license='TODO',
    entry_points={'console_scripts': [
        'control_node = pbb_control.control_node:main',
    ]},
)
