# Geração de Números Aleatórios Quânticos (QRNG) × Pseudoaleatórios Clássicos (PRNG)

Trabalho de Computação Quântica — **Josué Sucupira de Oliveira** e **Calebe Sucupira de Oliveira**.

## Estrutura do Repositório

- `qrng.py`: Circuito QRNG (8 qubits + portas Hadamard via Qiskit `AerSimulator` e `IBM Quantum SamplerV2`), modelo de ruído NISQ, extratores (**Von Neumann** e **SHA-256**) e PRNGs clássicos (LCG 8 bits e Mersenne Twister).
- `simulacao.py`: Simulação comparativa ($N = 16.384$ bits) com testes estatísticos (Monobit, Block Frequency, Runs, DFT/FFT, $\chi^2$ em bytes, Autocorrelação, Min-Entropia e Monte Carlo para $\pi$). Gera os gráficos em `figuras/` e salva `resultados.json`.
- `aplicacao.py`: **QRNG Lab** — aplicação prática com **Dashboard Web Interativo (`--web`)**, modo demonstração (`--demo`) e CLI (chaves criptográficas, senhas sem viés, sorteio Fisher-Yates, auditoria NISQ e Monte Carlo visual).
- `resultados.json` e `resultados_ibm_fez.json`: Métricas obtidas na simulação local e na execução real no processador `ibm_fez` da IBM Quantum.
- `figuras/`: Gráficos gerados pela simulação.
- `artigo/`: Artigo científico em LaTeX (`artigo.tex`) e PDF compilado (`artigo.pdf`).
- `apresentacao/`: Slides minimalistas em LaTeX Beamer (`apresentacao.tex` e `apresentacao.pdf`).

## Instalação e Execução

```bash
# Criar ambiente virtual e instalar dependências
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Rodar a simulação e gerar as figuras
python simulacao.py

# 1b. Incluir execução em hardware real da IBM Quantum (opcional)
export IBM_QUANTUM_TOKEN="SEU_TOKEN_AQUI"
python simulacao.py --ibm

# 2. Abrir o Dashboard Web Interativo (QRNG Lab)
python aplicacao.py --web

# 2b. Ou rodar demonstração rápida no terminal
python aplicacao.py --demo
```
