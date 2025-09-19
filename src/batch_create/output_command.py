SCRIPT_NAME = 'imu_acc2_rot_other_resnet'
for i in range(61, 69):
    print(f"python3 src/{SCRIPT_NAME}.py settings/{SCRIPT_NAME}/{i}.yaml > result/{SCRIPT_NAME}/{i}.txt")