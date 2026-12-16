from setuptools import setup

setup(
    name='pbb_planning',
    version='0.1.0',
    packages=['pbb_planning'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/pbb_planning']),
        ('share/pbb_planning', ['package.xml']),
    ],
    entry_points={'console_scripts': ['planning_node = pbb_planning.planning_node:main']},
)
