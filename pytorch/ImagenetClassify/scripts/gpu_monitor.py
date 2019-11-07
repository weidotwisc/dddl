import sys
import time
import subprocess
import traceback
import argparse
import random


GPU_STAT_COM = [
    "nvidia-smi",
    "--query-gpu=index,memory.used,utilization.gpu",
    "--format=csv,nounits,noheader"
]

MIN_SLEEP_TIME = 60
MIN_IDLE_TIME = 20
D_T = 10


def montior_gpu(poss_devices, sleep_time, max_idle_count, idle_time, max_total_wait, rando):
    gpu_id = -1
    idle_count = 0
    start_t = time.time()
    while time.time() - start_t < max_total_wait:
        gpu_stats = subprocess.check_output(GPU_STAT_COM, encoding="utf-8").split("\n")
        temp_gpu_id = -1
        for device_line in gpu_stats:
            if device_line:
                device_line = [int(val) for val in device_line.split(", ")]
                if device_line[1] < 100 and device_line[2] == 0 and device_line[0] in poss_devices:
                    temp_gpu_id = device_line[0]
                    break
        if temp_gpu_id < 0:
            idle_count = 0
            gpu_id = -1
            curr_sleep_t = sleep_time
            min_sleep_t = MIN_SLEEP_TIME
        else:
            if temp_gpu_id == gpu_id:
                idle_count += 1
                if idle_count == max_idle_count:
                    return gpu_id
            else:
                gpu_id = temp_gpu_id
                idle_count = 1
            curr_sleep_t = idle_time
            min_sleep_t = MIN_IDLE_TIME
        time.sleep(curr_sleep_t if not rando else random.randint(min_sleep_t, curr_sleep_t))
    return -1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sleep_time", type=int, default=MIN_SLEEP_TIME)
    parser.add_argument("--max_idle_count", type=int, default=4)
    parser.add_argument("--idle_time", type=int, default=MIN_IDLE_TIME)
    parser.add_argument("--max_total_wait", type=float, default=43200.0)
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--rando", default=False, action="store_true")
    parser.add_argument("--verbose", default=False, action="store_true")

    args = parser.parse_args()

    assert args.sleep_time >= MIN_SLEEP_TIME, "sleep_time must be >= {} sec".format(MIN_SLEEP_TIME)
    assert args.max_idle_count >= 1, "max_idle_count must be >= 1"
    assert args.idle_time >= MIN_IDLE_TIME, "idle_time must be >= {} sec".format(MIN_IDLE_TIME)
    assert args.max_total_wait >= 0, "max_total_wait must be >= 1 sec"

    if args.sleep_time == MIN_SLEEP_TIME:
        args.sleep_time = MIN_SLEEP_TIME + D_T

    if args.idle_time == MIN_IDLE_TIME:
        args.idle_time = MIN_IDLE_TIME + D_T

    if args.verbose:
        for arg in vars(args):
            print('{}: {}'.format(arg, getattr(args, arg)))
    try:
        open_gpu = montior_gpu(
            args.devices,
            args.sleep_time,
            args.max_idle_count,
            args.idle_time,
            args.max_total_wait,
            args.rando
        )
        ret_val = open_gpu
    except:
        traceback.print_exc()
        ret_val = -1

    sys.exit(ret_val)
