# omniwheel_mujoco

![omniwheel_mujoco](docs/mujoco.png)

## Clone & Run

```bash
git clone --recursive https://github.com/Abanesjo/omniwheel_mujoco
cd omniwheel_mujoco
./build_and_run.sh
```

Starts paused: `Space` to run, `Backspace` to reset.
Config: `simulate/config.yaml` · DDS: `cyclonedds.xml`

![publish_rate](docs/hz.png)

## Test Command

```bash
ros2 topic pub -r 100 /omni/cmd_wrench geometry_msgs/msg/Wrench \
  "{force: {x: 1.0, y: 0.0, z: 0.0}, torque: {x: 0.0, y: 0.0, z: 0.0}}"
```

## Topics

| Topic | Type | Direction |
|---|---|---|
| `/omni/cmd_wrench` | `geometry_msgs/Wrench` | In |
| `/odometry/filtered` | `nav_msgs/Odometry` | Out |
| `/tf` | `tf2_msgs/TFMessage` | Out (`odom -> base_footprint`) |
| `/joint_states` | `sensor_msgs/JointState` | Out (`Wheel_{1,2,3}_RotJoint`, `Pendulum_Joint_{1,2}`) |
| `/omni/wheel_odometry` | `geometry_msgs/TwistWithCovarianceStamped` | Out |
| `/omni/encoder_angles` | `std_msgs/Float32MultiArray` | Out |
| `/clock` | `rosgraph_msgs/Clock` | Out |
