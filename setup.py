from setuptools import find_packages, setup

package_name = 'px4_dive_recovery'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test', 'tests']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ulfric',
    maintainer_email='celalgurlek.sm@gmail.com',
    description='Autonomous fixed-wing dive and G-limited pull-up recovery GNC package.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'dive_recovery_node = px4_dive_recovery.dive_recovery_node:main',
        ],
    },
)
