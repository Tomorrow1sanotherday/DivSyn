import json
with open("/mnt/sda/runhaofu/CopulaSyn_v2/data/cub2011/coobjects_20251231_173702.json", "r") as f:
    data = json.load(f)
    len(data)
    print(len(data))