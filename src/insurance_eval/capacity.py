"""Capacity steps and one-factor sensitivity using observed batch service rates."""
from math import ceil, floor
from insurance_eval.economics import HOURS, provision


def compare(speed, share, alternative, residual=0, calls=1_000_000, *,
            peak=5, utilization=.70, hourly=.50, spare=0, ops=0, price_factor=1):
    """Compare on generation and optional local costs only. Never charge busy time twice."""
    if not 0 < share <= 1 or price_factor <= 0 or calls <= 0:
        raise ValueError("Invalid workload")
    serving = provision(calls*share, speed, peak=peak, utilization=utilization,
                        spare=spare, hourly=hourly, ops=ops)
    saving = (alternative-residual)*price_factor
    capacity = speed*utilization*HOURS*3600/(peak*share)
    per_gpu = hourly*HOURS
    # A break-even inside step k must fall within k GPUs' capacity.
    surplus = capacity*saving-per_gpu
    fixed = spare*per_gpu+ops
    crossing = None
    if saving > 0 and surplus > 0:
        k = max(1, ceil(fixed/surplus))
        for n in range(k,k+100):
            point = max(1,ceil((n*per_gpu+fixed)/saving))
            if point <= floor(n*capacity):
                crossing = point
                break
    return dict(**serving,calls_per_active_gpu=floor(capacity),
                first_competitive_volume=crossing,
                full_cost_usd=serving["with_ops_usd"]+calls*residual*price_factor,
                premium_usd=serving["with_ops_usd"]-calls*saving,
                alternative_usd=calls*alternative*price_factor)


def sensitivity(data):
    prices = data["per_call_usd"]
    conditions = {"baseline":{}, "flat_peak":{"peak":1},"peak_10x":{"peak":10},
                  "half_gpu_price":{"hourly":.25},"double_gpu_price":{"hourly":1},
                  "util_50":{"utilization":.5},"one_spare":{"spare":1},
                  "ops_250":{"ops":250},"api_half_price":{"price_factor":.5}}
    result = {}
    for name,arm in [("local","base"),("tuned_nano","tuned")]:
        residual = prices["template_nano"] if name=="tuned_nano" else 0
        for batch in (1,4):
            key = f"{arm}_{batch}"
            speed = data["gpu"]["measurements"][key]["rps"]
            result[key] = {label:compare(speed,data["gpu_share"][name],prices["budget"],residual,**params)
                           for label,params in conditions.items()}
    return result
