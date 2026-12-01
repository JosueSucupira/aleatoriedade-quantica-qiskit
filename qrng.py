"""Módulo de geração de bits aleatórios: QRNG (Qiskit) e PRNGs clássicos."""

from __future__ import annotations

import hashlib
import math
import os
import random
from typing import List, Tuple

from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


def build_qrng_circuit(num_qubits: int = 8) -> QuantumCircuit:
    """Constrói um circuito QRNG aplicando portas Hadamard e medição."""
    qc = QuantumCircuit(num_qubits, num_qubits)
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def _build_noise_model(depol_prob: float = 0.02, readout_prob: float = 0.03) -> NoiseModel:
    """Cria um modelo simples de ruído NISQ (despolarização + erro de leitura)."""
    noise_model = NoiseModel()
    if depol_prob > 0:
        noise_model.add_all_qubit_quantum_error(depolarizing_error(depol_prob, 1), ["h"])
    if readout_prob > 0:
        # Erro assimétrico leve para evidenciar viés físico em hardware sem calibração
        ro_error = ReadoutError([
            [1.0 - readout_prob, readout_prob],
            [readout_prob * 2.0, 1.0 - readout_prob * 2.0],
        ])
        noise_model.add_all_qubit_readout_error(ro_error)
    return noise_model


def gerar_bits_qrng(
    n_bits: int,
    num_qubits: int = 8,
    depol_prob: float = 0.0,
    readout_prob: float = 0.0,
    seed_simulator: int | None = None,
) -> List[int]:
    """Gera `n_bits` usando circuito Hadamard simulado no Qiskit AerSimulator."""
    if n_bits <= 0:
        return []

    qc = build_qrng_circuit(num_qubits=num_qubits)
    shots = math.ceil(n_bits / num_qubits)

    if depol_prob > 0 or readout_prob > 0:
        noise_model = _build_noise_model(depol_prob=depol_prob, readout_prob=readout_prob)
        simulator = AerSimulator(noise_model=noise_model)
    else:
        simulator = AerSimulator()

    run_kwargs = {"shots": shots, "memory": True}
    if seed_simulator is not None:
        run_kwargs["seed_simulator"] = seed_simulator

    result = simulator.run(qc, **run_kwargs).result()
    memory = result.get_memory(qc)

    bits: List[int] = []
    for bitstring in memory:
        for ch in bitstring:
            bits.append(int(ch))
            if len(bits) == n_bits:
                return bits
    return bits


def gerar_bits_mersenne_twister(n_bits: int, seed: int = 42) -> List[int]:
    """Gera `n_bits` usando o PRNG Mersenne Twister (módulo padrão `random`)."""
    rng = random.Random(seed)
    return [rng.getrandbits(1) for _ in range(n_bits)]


def gerar_bits_lcg(
    n_bits: int,
    seed: int = 7,
    a: int = 137,
    c: int = 187,
    m: int = 256,
) -> List[int]:
    """Gera `n_bits` usando um Gerador Congruente Linear (LCG) de período curto.

    Usa parâmetros clássicos de 8 bits (m=256) para ilustrar limitações de PRNGs
    simples, como periodicidade curta e padrões estruturais em baixa dimensão.
    """
    x = seed % m
    bits: List[int] = []
    while len(bits) < n_bits:
        x = (a * x + c) % m
        for shift in range(7, -1, -1):
            bits.append((x >> shift) & 1)
            if len(bits) == n_bits:
                break
    return bits


def bits_para_bytes(bits: List[int]) -> List[int]:
    """Agrupa uma lista de bits em bytes inteiros (0 a 255)."""
    usable = (len(bits) // 8) * 8
    out: List[int] = []
    for i in range(0, usable, 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | b
        out.append(val)
    return out


def gerar_bits_ibm_quantum(
    n_bits: int,
    num_qubits: int = 8,
    backend_name: str | None = None,
    instance: str | None = None,
) -> Tuple[List[int], str]:
    """Gera `n_bits` em hardware real da IBM Quantum via Qiskit Runtime SamplerV2.

    Lê o token da variável de ambiente `IBM_QUANTUM_TOKEN` (ou usa a conta já
    salva localmente via `QiskitRuntimeService.save_account`).
    """
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    if n_bits <= 0:
        return [], "none"

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    service_kwargs = {}
    if token:
        service_kwargs["channel"] = "ibm_quantum_platform"
        service_kwargs["token"] = token
    if instance:
        service_kwargs["instance"] = instance

    service = QiskitRuntimeService(**service_kwargs)
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(
            operational=True, simulator=False, min_num_qubits=num_qubits
        )

    qc = build_qrng_circuit(num_qubits=num_qubits)
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_qc = pm.run(qc)

    shots = math.ceil(n_bits / num_qubits)
    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_qc], shots=shots)
    result = job.result()
    bitstrings = result[0].data.c.get_bitstrings()

    bits: List[int] = []
    for bitstring in bitstrings:
        for ch in bitstring:
            bits.append(int(ch))
            if len(bits) == n_bits:
                return bits, backend.name
    return bits, backend.name


def extrator_von_neumann(bits: List[int]) -> List[int]:
    """Remove viés de hardware usando o extrator clássico de von Neumann.

    Para cada par disjunto (b0, b1):
    - (0, 1) -> emite 0
    - (1, 0) -> emite 1
    - (0, 0) ou (1, 1) -> descarta
    """
    out: List[int] = []
    usable = (len(bits) // 2) * 2
    for i in range(0, usable, 2):
        b0, b1 = bits[i], bits[i + 1]
        if b0 != b1:
            out.append(b0)
    return out


def extrator_sha256(bits: List[int], bloco_bits: int = 512) -> List[int]:
    """Condicionamento criptográfico (SHA-256) sobre blocos brutos de entropia."""
    out: List[int] = []
    for i in range(0, len(bits) - bloco_bits + 1, bloco_bits):
        bloco_bytes = bytes(bits_para_bytes(bits[i : i + bloco_bits]))
        digest = hashlib.sha256(bloco_bytes).digest()
        for byte in digest:
            for shift in range(7, -1, -1):
                out.append((byte >> shift) & 1)
    return out
