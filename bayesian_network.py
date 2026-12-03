"""Rede Bayesiana para diagnóstico do farol de bicicleta movido a dínamo.

Implementa as CPTs e a inferência exata por enumeração para a 1a Questão
(itens a-e) da atividade de Raciocínio Probabilístico (FIA - UFAM).
"""

from itertools import product

# Domínios das variáveis
DOMAINS = {
    "Str": ("dry", "wet", "snow_covered"),
    "Flw": (True, False),
    "B": (True, False),
    "K": (True, False),
    "R": (True, False),
    "V": (True, False),
    "Li": (True, False),
}

# CPTs das variáveis raiz (item c - valores plausíveis)
P_STR = {
    "dry": 0.60,
    "wet": 0.30,
    "snow_covered": 0.10,
}

P_FLW = {True: 0.10, False: 0.90}
P_B = {True: 0.95, False: 0.05}
P_K = {True: 0.95, False: 0.05}

# P(R = True | Str, Flw)
P_R_GIVEN_STR_FLW = {
    ("dry", False): 0.02,
    ("dry", True): 0.20,
    ("wet", False): 0.15,
    ("wet", True): 0.50,
    ("snow_covered", False): 0.40,
    ("snow_covered", True): 0.85,
}

# P(V = True | R)
P_V_GIVEN_R = {
    True: 0.10,
    False: 0.98,
}

# P(Li = True | V, B, K) - fornecida no enunciado
P_LI_GIVEN_V_B_K = {
    (True, True, True): 0.99,
    (True, True, False): 0.01,
    (True, False, True): 0.01,
    (True, False, False): 0.001,
    (False, True, True): 0.30,
    (False, True, False): 0.005,
    (False, False, True): 0.005,
    (False, False, False): 0.0,
}


def prob_r(r: bool, str_val: str, flw: bool) -> float:
    p_true = P_R_GIVEN_STR_FLW[(str_val, flw)]
    return p_true if r else 1.0 - p_true


def prob_v(v: bool, r: bool) -> float:
    p_true = P_V_GIVEN_R[r]
    return p_true if v else 1.0 - p_true


def prob_li(li: bool, v: bool, b: bool, k: bool) -> float:
    p_true = P_LI_GIVEN_V_B_K[(v, b, k)]
    return p_true if li else 1.0 - p_true


def joint_prob(str_val: str, flw: bool, b: bool, k: bool, r: bool, v: bool, li: bool) -> float:
    """Fatoração completa P(Str, Flw, B, K, R, V, Li)."""
    return (
        P_STR[str_val]
        * P_FLW[flw]
        * P_B[b]
        * P_K[k]
        * prob_r(r, str_val, flw)
        * prob_v(v, r)
        * prob_li(li, v, b, k)
    )


def verify_distribution() -> None:
    """Verifica que a distribuição conjunta soma 1.0."""
    total = sum(
        joint_prob(*vals)
        for vals in product(
            DOMAINS["Str"],
            DOMAINS["Flw"],
            DOMAINS["B"],
            DOMAINS["K"],
            DOMAINS["R"],
            DOMAINS["V"],
            DOMAINS["Li"],
        )
    )
    assert abs(total - 1.0) < 1e-12, f"Soma esperada 1.0, obtida {total}"


def query_v_given_str(str_val: str) -> dict[bool, float]:
    """Calcula P(V | Str = str_val) por enumeração exata."""
    dist = {True: 0.0, False: 0.0}
    for v in DOMAINS["V"]:
        for flw, b, k, r, li in product(
            DOMAINS["Flw"], DOMAINS["B"], DOMAINS["K"], DOMAINS["R"], DOMAINS["Li"]
        ):
            dist[v] += joint_prob(str_val, flw, b, k, r, v, li)
    norm = dist[True] + dist[False]
    return {v: p / norm for v, p in dist.items()}


if __name__ == "__main__":
    verify_distribution()
    res = query_v_given_str("snow_covered")
    print("Distribuição conjunta verificada (soma = 1.0).")
    print(f"P(V = t | Str = snow_covered) = {res[True]:.6f}")
    print(f"P(V = f | Str = snow_covered) = {res[False]:.6f}")
