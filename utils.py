def calculate_emi(principal, annual_rate_percent, months):
    r = annual_rate_percent / 100.0 / 12.0
    if months <= 0:
        return 0.0
    if r == 0:
        return principal / months
    emi = principal * r * (1 + r)**months / ((1 + r)**months - 1)
    return emi
