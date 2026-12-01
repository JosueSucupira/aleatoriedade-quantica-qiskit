"""Simulação comparativa avançada entre QRNG (Qiskit/IBM) e PRNGs clássicos.

Inclui bateria inspirada no NIST SP 800-22 (Monobit, Block Frequency, Runs,
Espectro DFT), Min-Entropia, Qui-Quadrado em bytes, Autocorrelação,
pós-processamento com Extrator de Von Neumann e convergência de Monte Carlo (π).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from qrng import (
    bits_para_bytes,
    build_qrng_circuit,
    extrator_von_neumann,
    gerar_bits_ibm_quantum,
    gerar_bits_lcg,
    gerar_bits_mersenne_twister,
    gerar_bits_qrng,
)

N_BITS = 16384  # 128 x 128 bits = 2048 bytes
FIG_DIR = "figuras"


def entropia_shannon(bits: List[int]) -> float:
    """Calcula a entropia de Shannon (em bits/bit) da sequência binária."""
    n = len(bits)
    if n == 0:
        return 0.0
    p1 = sum(bits) / n
    p0 = 1.0 - p1
    h = 0.0
    for p in (p0, p1):
        if p > 0:
            h -= p * math.log2(p)
    return h


def min_entropia(bits: List[int]) -> float:
    """Calcula a Min-Entropia H_inf = -log2(max(p0, p1)) (em bits/bit)."""
    n = len(bits)
    if n == 0:
        return 0.0
    p1 = sum(bits) / n
    p_max = max(p1, 1.0 - p1)
    return -math.log2(p_max) if p_max > 0 else 0.0


def teste_block_frequency(bits: List[int], block_size: int = 128) -> float:
    """Teste de Frequência em Blocos (NIST SP 800-22)."""
    n_blocks = len(bits) // block_size
    if n_blocks == 0:
        return 0.0
    arr = np.array(bits[: n_blocks * block_size], dtype=float).reshape((n_blocks, block_size))
    props = np.mean(arr, axis=1)
    chi2_stat = 4.0 * block_size * float(np.sum((props - 0.5) ** 2))
    return float(stats.chi2.sf(chi2_stat, df=n_blocks))


def teste_runs(bits: List[int]) -> Dict[str, float]:
    """Teste de Runs (Wald-Wolfowitz) para independência sequencial de bits."""
    n = len(bits)
    n1 = sum(bits)
    n0 = n - n1
    if n0 == 0 or n1 == 0:
        return {"runs": 1, "esperado": 1.0, "p_valor": 0.0}

    runs = 1 + sum(1 for i in range(1, n) if bits[i] != bits[i - 1])
    esperado = 1.0 + (2.0 * n0 * n1) / n
    variancia = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n**2 * (n - 1))
    z = (runs - esperado) / math.sqrt(variancia)
    p_valor = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {"runs": int(runs), "esperado": round(esperado, 2), "p_valor": p_valor}


def teste_espectral_dft(bits: List[int]) -> Dict[str, object]:
    """Teste Espectral via Transformada Discreta de Fourier (NIST SP 800-22)."""
    n = len(bits)
    x = 2.0 * np.array(bits, dtype=float) - 1.0
    s = np.fft.fft(x)
    mags = np.abs(s[: n // 2])
    t_lim = math.sqrt(math.log(1.0 / 0.05) * n)
    n0 = 0.95 * n / 2.0
    n1 = float(np.sum(mags[1:] < t_lim))  # exclui componente DC
    d = (n1 - n0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    p_valor = float(math.erfc(abs(d) / math.sqrt(2.0)))
    return {"p_valor": p_valor, "mags": mags, "limiar": t_lim}


def autocorrelacoes(bits: List[int], max_lag: int = 10) -> List[float]:
    """Calcula a autocorrelação normalizada para lags de 1 até `max_lag`."""
    arr = np.array(bits, dtype=float)
    arr = arr - np.mean(arr)
    var = np.sum(arr**2)
    if var == 0:
        return [0.0] * max_lag
    return [float(np.sum(arr[:-lag] * arr[lag:]) / var) for lag in range(1, max_lag + 1)]


def estimar_pi_monte_carlo(bits: List[int]) -> Dict[str, object]:
    """Estima π via Monte Carlo usando pares (x, y) de 8 bits cada (1024 pontos)."""
    n_pontos = len(bits) // 16
    if n_pontos == 0:
        return {"pi_est": 0.0, "erro": math.pi, "curva": []}
    arr = np.array(bits[: n_pontos * 16], dtype=np.uint8).reshape((n_pontos, 2, 8))
    weights = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=float)
    coords = np.sum(arr * weights, axis=2) / 255.0
    dentro = (coords[:, 0] ** 2 + coords[:, 1] ** 2) <= 1.0
    curva = 4.0 * np.cumsum(dentro) / np.arange(1, n_pontos + 1)
    pi_est = float(curva[-1])
    return {"pi_est": pi_est, "erro": abs(pi_est - math.pi), "curva": curva}


def avaliar_gerador(nome: str, bits: List[int]) -> Dict[str, object]:
    """Executa bateria estendida de testes estatísticos em uma sequência de bits."""
    n = len(bits)
    ones = sum(bits)
    prop_1 = ones / n
    entropia = entropia_shannon(bits)
    h_min = min_entropia(bits)

    monobit_p = float(stats.binomtest(ones, n=n, p=0.5).pvalue)
    block_p = teste_block_frequency(bits, block_size=128)

    bytes_seq = bits_para_bytes(bits)
    freq = np.bincount(bytes_seq, minlength=256)
    esperado_byte = len(bytes_seq) / 256.0
    chi2_stat, chi2_p = stats.chisquare(freq, f_exp=np.full(256, esperado_byte))

    runs_res = teste_runs(bits)
    dft_res = teste_espectral_dft(bits)
    ac = autocorrelacoes(bits, max_lag=10)
    mc_res = estimar_pi_monte_carlo(bits)

    return {
        "nome": nome,
        "n_bits": n,
        "prop_1": round(prop_1, 4),
        "prop_0": round(1.0 - prop_1, 4),
        "entropia": round(entropia, 6),
        "min_entropia": round(h_min, 6),
        "monobit_p": round(monobit_p, 4),
        "block_freq_p": round(block_p, 4),
        "chi2_stat": round(float(chi2_stat), 2),
        "chi2_p": round(float(chi2_p), 4),
        "runs": runs_res["runs"],
        "runs_esperado": runs_res["esperado"],
        "runs_p": round(runs_res["p_valor"], 4),
        "dft_p": round(dft_res["p_valor"], 4),
        "autocorr": ac,
        "max_abs_autocorr": round(max(abs(v) for v in ac), 4),
        "pi_est": round(mc_res["pi_est"], 5),
        "pi_erro": round(mc_res["erro"], 5),
        "_dft": dft_res,
        "_mc_curva": mc_res["curva"],
    }


def gerar_figuras(dados: Dict[str, List[int]], metricas: List[Dict[str, object]]) -> None:
    """Gera e salva todas as figuras comparativas em `figuras/`."""
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    n_gens = len(dados)
    paleta = ["#d9534f", "#f0ad4e", "#2b8cbe", "#e67e22", "#5cb85c", "#7b4ea3"]
    cores = paleta[:n_gens]

    # 1. Diagrama do circuito QRNG
    qc = build_qrng_circuit(num_qubits=8)
    fig_circ = qc.draw(output="mpl", fold=-1)
    fig_circ.suptitle("Circuito QRNG de 8 Qubits (Superposição via Hadamard)", fontsize=12, y=1.02)
    fig_circ.savefig(os.path.join(FIG_DIR, "circuito_qrng.png"), bbox_inches="tight")
    plt.close(fig_circ)

    # 2. Mapa de bits 2D (128x128)
    ncols = 2 if n_gens <= 4 else 3
    nrows = math.ceil(n_gens / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    axes_flat = list(np.array(axes).flat)
    for ax, (nome, bits) in zip(axes_flat, dados.items()):
        matriz = np.array(bits).reshape((128, 128))
        ax.imshow(matriz, cmap="binary", interpolation="nearest")
        ax.set_title(nome, fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes_flat[n_gens:]:
        ax.axis("off")
    fig.suptitle("Visualização Bitmap 128×128 dos Bits Gerados", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bitmap_2d.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. Proporção de bits 1 e Min-Entropia
    nomes = [m["nome"] for m in metricas]
    props = [m["prop_1"] for m in metricas]
    h_mins = [m["min_entropia"] for m in metricas]
    x = np.arange(len(nomes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax1.bar(x, props, color=cores, width=0.55, edgecolor="black", alpha=0.88)
    ax1.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="Ideal (0,50)")
    ax1.set_ylim(0.45, 0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(nomes, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Proporção de bits '1'")
    ax1.set_title("Equilíbrio de Bits (Monobit)")
    ax1.legend()
    for i, v in enumerate(props):
        ax1.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=8)

    ax2.bar(x, h_mins, color=cores, width=0.55, edgecolor="black", alpha=0.88)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Máximo (1,00)")
    ax2.set_ylim(0.95, 1.008)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nomes, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Min-Entropia $H_\\infty$ (bits/bit)")
    ax2.set_title("Min-Entropia (Pior Caso Criptográfico)")
    ax2.legend(loc="lower right")
    for i, v in enumerate(h_mins):
        ax2.text(i, v + 0.0015, f"{v:.4f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "distribuicao_bits.png"), bbox_inches="tight")
    plt.close(fig)

    # 4. Autocorrelação (lags 1 a 10)
    lags = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    marcadores = ["o", "s", "^", "v", "D", "P"][:n_gens]
    for m, cor, mk in zip(metricas, cores, marcadores):
        ax.plot(lags, m["autocorr"], marker=mk, color=cor, linewidth=1.7, label=m["nome"])
    conf = 1.96 / math.sqrt(N_BITS)
    ax.axhline(conf, color="gray", linestyle="--", linewidth=1, label="Limite 95% (±1,96/√N)")
    ax.axhline(-conf, color="gray", linestyle="--", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(lags)
    ax.set_xlabel("Lag (deslocamento em bits)")
    ax.set_ylabel("Autocorrelação")
    ax.set_title("Autocorrelação Sequencial (Lags 1 a 10)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "autocorrelacao.png"), bbox_inches="tight")
    plt.close(fig)

    # 5. Uniformidade de bytes (0-255)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.3 * nrows), sharex=True, sharey=True)
    axes_flat = list(np.array(axes).flat)
    for ax, (nome, bits), cor, m in zip(axes_flat, dados.items(), cores, metricas):
        b_seq = bits_para_bytes(bits)
        ax.hist(b_seq, bins=32, range=(0, 256), color=cor, edgecolor="black", alpha=0.8)
        ax.axhline(len(b_seq) / 32.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{nome} (χ² p={m['chi2_p']:.4f})", fontsize=10)
        ax.set_ylabel("Frequência")
    for ax in axes_flat[n_gens:]:
        ax.axis("off")
    for ax in axes_flat[max(0, n_gens - ncols) : n_gens]:
        ax.set_xlabel("Valor do Byte (0–255)")
    fig.suptitle("Distribuição de Bytes Agrupados (2048 bytes)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "uniformidade_bytes.png"), bbox_inches="tight")
    plt.close(fig)

    # 6. Espectro DFT (NIST SP 800-22) - LCG vs QRNG Ideal vs QRNG Ruído+VN
    destaque_indices = [0, 2, min(4, n_gens - 1)]
    fig, axes = plt.subplots(1, len(destaque_indices), figsize=(12.5, 3.8), sharey=True)
    freqs = np.arange(1, N_BITS // 2)
    for ax, idx in zip(axes, destaque_indices):
        m = metricas[idx]
        dft = m["_dft"]
        ax.plot(freqs, dft["mags"][1:], color=cores[idx], linewidth=0.5, alpha=0.85)
        ax.axhline(dft["limiar"], color="black", linestyle="--", linewidth=1.2, label="Limiar 95% (T)")
        ax.set_title(f"{m['nome']}\n(DFT p={m['dft_p']:.4f})", fontsize=10)
        ax.set_xlabel("Frequência k")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Magnitude |S(k)|")
    fig.suptitle("Análise Espectral DFT (Detecção de Periodicidade Oculta)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "espectro_dft.png"), bbox_inches="tight")
    plt.close(fig)

    # 7. Convergência de Monte Carlo para π
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    pts = np.arange(1, N_BITS // 16 + 1)
    for m, cor in zip(metricas, cores):
        curva = m["_mc_curva"]
        ax.plot(pts, curva, color=cor, linewidth=1.5, alpha=0.9, label=f"{m['nome']} (π≈{m['pi_est']:.4f})")
    ax.axhline(math.pi, color="black", linestyle="--", linewidth=1.3, label=f"Valor exato (π≈{math.pi:.5f})")
    ax.set_ylim(2.7, 3.6)
    ax.set_xlabel("Número de pontos aleatórios (x, y)")
    ax.set_ylabel("Estimativa de π")
    ax.set_title("Convergência do Método de Monte Carlo para Estimativa de π (1024 pontos)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "monte_carlo_pi.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulação comparativa avançada QRNG vs PRNG.")
    parser.add_argument("--ibm", action="store_true", help="Inclui execução em hardware IBM Quantum.")
    parser.add_argument("--ibm-backend", default=None, help="Nome do backend IBM (ex.: ibm_fez).")
    parser.add_argument("--ibm-instance", default=None, help="CRN/instância IBM Quantum (opcional).")
    args = parser.parse_args()

    print(f"Executando simulação avançada com N = {N_BITS} bits por gerador...\n")

    bits_ruido_bruto = gerar_bits_qrng(
        N_BITS * 4 + 4096, num_qubits=8, depol_prob=0.02, readout_prob=0.03, seed_simulator=123
    )
    bits_vn = extrator_von_neumann(bits_ruido_bruto)[:N_BITS]

    dados: Dict[str, List[int]] = {
        "LCG (8 bits)": gerar_bits_lcg(N_BITS, seed=7),
        "Mersenne Twister": gerar_bits_mersenne_twister(N_BITS, seed=42),
        "QRNG Ideal (Qiskit)": gerar_bits_qrng(N_BITS, num_qubits=8, seed_simulator=123),
        "QRNG Ruído (NISQ)": bits_ruido_bruto[:N_BITS],
        "QRNG Ruído + Von Neumann": bits_vn,
    }

    if args.ibm:
        print("Enviando circuito para a IBM Quantum (pode levar alguns instantes na fila)...")
        bits_ibm, nome_backend = gerar_bits_ibm_quantum(
            N_BITS,
            num_qubits=8,
            backend_name=args.ibm_backend,
            instance=args.ibm_instance,
        )
        dados[f"IBM Quantum ({nome_backend})"] = bits_ibm
        print(f"Execução concluída no backend '{nome_backend}'.\n")

    metricas = [avaliar_gerador(nome, bits) for nome, bits in dados.items()]
    gerar_figuras(dados, metricas)

    # Remove objetos numpy internos antes de serializar JSON
    metricas_json = [
        {k: v for k, v in m.items() if not k.startswith("_")}
        for m in metricas
    ]
    with open("resultados.json", "w", encoding="utf-8") as f:
        json.dump(metricas_json, f, indent=2, ensure_ascii=False)

    cabecalho = (
        f"{'Gerador':<26} | {'Prop 1':>6} | {'H_inf':>6} | {'Mono p':>6} | "
        f"{'Blk p':>6} | {'Chi2 p':>6} | {'Runs p':>6} | {'DFT p':>6} | {'Max|AC|':>7} | {'Erro π':>7}"
    )
    print(cabecalho)
    print("-" * len(cabecalho))
    for m in metricas:
        print(
            f"{m['nome']:<26} | {m['prop_1']:>6.4f} | {m['min_entropia']:>6.4f} | "
            f"{m['monobit_p']:>6.4f} | {m['block_freq_p']:>6.4f} | {m['chi2_p']:>6.4f} | "
            f"{m['runs_p']:>6.4f} | {m['dft_p']:>6.4f} | {m['max_abs_autocorr']:>7.4f} | {m['pi_erro']:>7.5f}"
        )
    print(f"\nFiguras salvas em '{FIG_DIR}/' e resultados salvos em 'resultados.json'.")


if __name__ == "__main__":
    main()
