def price_multiplier(predicted, typical_demand, k_min=0.8, k_max=1.5, alpha=0.5):
    ratio = predicted / max(typical_demand, 1.0)
    return min(k_max, max(k_min, ratio ** alpha))