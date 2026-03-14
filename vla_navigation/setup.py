from setuptools import setup, find_packages

package_name = 'vla_navigation'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/vla_dwa_demo.launch.py',
            'launch/vla_vfh_demo.launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/vla_nav_config.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@todo.todo',
    description='VLA-enhanced navigation for TurtleBot3 with CLIP grounding and semantic mapping',
    license='MIT',
    entry_points={
        'console_scripts': [
            'vla_nav_node = vla_navigation.vla_nav_node:main',
            'vla_commander = vla_navigation.vla_commander:main',
        ],
    },
)
