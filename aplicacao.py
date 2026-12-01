"""Aplicação prática de QRNG (Qiskit): Dashboard Web, CLI, chaves, senhas, sorteios e Monte Carlo."""

from __future__ import annotations

import argparse
import json
import math
import string
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import List

from qrng import (
    bits_para_bytes,
    extrator_sha256,
    extrator_von_neumann,
    gerar_bits_lcg,
    gerar_bits_qrng,
)


def qrng_randbelow(limite: int) -> int:
    """Retorna inteiro uniforme em [0, limite) usando amostragem por rejeição."""
    if limite <= 1:
        return 0
    k = math.ceil(math.log2(limite))
    while True:
        bits = gerar_bits_qrng(k, num_qubits=min(8, max(1, k)))
        valor = 0
        for b in bits:
            valor = (valor << 1) | b
        if valor < limite:
            return valor


def gerar_chave_hex(num_bits: int = 256, usar_extrator: bool = True) -> str:
    """Gera uma chave criptográfica hexadecimal a partir de bits quânticos."""
    if usar_extrator:
        brutos = gerar_bits_qrng(num_bits * 2, num_qubits=8)
        bits = extrator_sha256(brutos, bloco_bits=256)[:num_bits]
    else:
        bits = gerar_bits_qrng(num_bits, num_qubits=8)
    bytes_chave = bits_para_bytes(bits)
    return bytes(bytes_chave).hex()


def gerar_senha(tamanho: int = 16) -> str:
    """Gera uma senha segura usando o alfabeto imprimível sem viés de módulo."""
    alfabeto = string.ascii_letters + string.digits + "!@#$%&*-_"
    return "".join(alfabeto[qrng_randbelow(len(alfabeto))] for _ in range(tamanho))


def sortear_itens(itens: List[str], quantidade: int = 1) -> List[str]:
    """Realiza sorteio justo sem reposição usando Fisher-Yates quântico."""
    pool = list(itens)
    n = len(pool)
    quantidade = min(quantidade, n)
    for i in range(quantidade):
        j = i + qrng_randbelow(n - i)
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:quantidade]


def auditoria_rapida(n_bits: int = 1024) -> dict:
    """Gera um lote de bits quânticos (com e sem extrator) e calcula métricas."""
    brutos = gerar_bits_qrng(n_bits * 4, num_qubits=8, depol_prob=0.02, readout_prob=0.03)
    debiased = extrator_von_neumann(brutos)[:n_bits]
    amostra = brutos[:n_bits]

    def _stats(seq: List[int]) -> dict:
        n = len(seq)
        ones = sum(seq)
        p1 = ones / n if n else 0.0
        p0 = 1.0 - p1
        h = -sum(p * math.log2(p) for p in (p0, p1) if p > 0)
        h_min = -math.log2(max(p0, p1)) if n else 0.0
        return {"n": n, "ones": ones, "p1": round(p1, 4), "entropia": round(h, 6), "min_entropia": round(h_min, 6)}

    return {"nisq_bruto": _stats(amostra), "pos_von_neumann": _stats(debiased)}


def simular_monte_carlo_web(n_pontos: int = 400) -> dict:
    """Gera pontos (x, y) via QRNG e LCG para comparação visual de Monte Carlo π."""
    n_bits = n_pontos * 16
    bits_q = gerar_bits_qrng(n_bits, num_qubits=8)
    bits_l = gerar_bits_lcg(n_bits, seed=7)

    def _pts(bits: List[int]) -> dict:
        pts = []
        dentro = 0
        for i in range(n_pontos):
            bx = bits[i * 16 : i * 16 + 8]
            by = bits[i * 16 + 8 : (i + 1) * 16]
            x = sum(b << (7 - j) for j, b in enumerate(bx)) / 255.0
            y = sum(b << (7 - j) for j, b in enumerate(by)) / 255.0
            ok = (x * x + y * y) <= 1.0
            if ok:
                dentro += 1
            pts.append([round(x, 4), round(y, 4), ok])
        return {"pontos": pts, "pi_est": round(4.0 * dentro / n_pontos, 5)}

    return {"qrng": _pts(bits_q), "lcg": _pts(bits_l)}


HTML_PAGE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>QRNG Lab — Computação Quântica</title>
<style>
  :root {
    color-scheme: light;
    --bg: #f3f4f6;
    --surface: #ffffff;
    --border: #cbd5e1;
    --ink: #111827;
    --muted: #374151;
    --accent: #0f766e;
    --accent-hover: #0d645d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Noto Sans", "DejaVu Sans", Arial, sans-serif;
    line-height: 1.5;
    padding: 32px 20px;
  }
  .wrap { max-width: 980px; margin: 0 auto; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    padding-bottom: 16px;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 1.4rem; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
  header p { margin: 4px 0 0; font-size: 0.9rem; color: var(--muted); }
  .authors { font-size: 0.85rem; color: var(--muted); text-align: right; white-space: nowrap; font-weight: 500; }
  .layout { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 760px) { .layout { grid-template-columns: 1fr; } header { flex-direction: column; align-items: flex-start; } .authors { text-align: left; } }
  .panel {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 18px;
  }
  .panel.full { grid-column: 1 / -1; }
  .panel h2 { margin: 0 0 6px; font-size: 1.02rem; font-weight: 600; color: var(--ink); }
  .desc { margin: 0 0 14px; font-size: 0.86rem; color: var(--muted); }
  .row { display: flex; gap: 8px; align-items: center; margin-bottom: 10px; }
  label { display: block; font-size: 0.85rem; font-weight: 500; color: var(--ink); margin-bottom: 4px; }
  input, select, option {
    font-family: inherit;
    width: 100%;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: #ffffff;
    color: var(--ink);
    font-size: 0.9rem;
    margin-bottom: 10px;
  }
  .row input, .row select { margin-bottom: 0; }
  button {
    font-family: inherit;
    background: var(--accent);
    color: #ffffff;
    border: none;
    padding: 8px 14px;
    border-radius: 4px;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  button:hover { background: var(--accent-hover); }
  .out {
    margin-top: 10px;
    padding: 10px 12px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 4px;
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 0.84rem;
    word-break: break-all;
    min-height: 38px;
    color: var(--ink);
  }
  .mc-grid { display: flex; gap: 24px; flex-wrap: wrap; margin-top: 14px; }
  .mc-box .cap { font-size: 0.85rem; font-weight: 500; color: var(--ink); margin-bottom: 6px; }
  canvas { background: #ffffff; border: 1px solid var(--border); border-radius: 4px; display: block; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>QRNG Lab</h1>
      <p>Gerador Quântico de Números Aleatórios &mdash; Qiskit, Von Neumann e SHA-256</p>
    </div>
    <div class="authors">Josué S. de Oliveira &amp; Calebe S. de Oliveira</div>
  </header>

  <div class="layout">
    <section class="panel">
      <h2>Chave Criptográfica</h2>
      <p class="desc">Extração quântica condicionada com SHA-256.</p>
      <div class="row">
        <select id="keyBits">
          <option value="128">128 bits</option>
          <option value="256" selected>256 bits</option>
          <option value="512">512 bits</option>
        </select>
        <button onclick="genKey()">Gerar Chave (SHA-256)</button>
      </div>
      <div id="keyOut" class="out">Aguardando geração...</div>
    </section>

    <section class="panel">
      <h2>Senha Segura</h2>
      <p class="desc">Amostragem por rejeição sem viés de módulo.</p>
      <div class="row">
        <input id="pwdLen" type="number" value="18" min="8" max="64" />
        <button onclick="genPwd()">Gerar Senha</button>
      </div>
      <div id="pwdOut" class="out">Aguardando geração...</div>
    </section>

    <section class="panel">
      <h2>Sorteio Auditável</h2>
      <p class="desc">Embaralhamento Fisher-Yates com índices quânticos.</p>
      <label>Participantes</label>
      <input id="drawList" value="Alice, Bob, Carlos, Diana, Eduardo, Fernanda" />
      <div class="row">
        <input id="drawQty" type="number" value="2" min="1" max="10" style="max-width:90px" />
        <button onclick="runDraw()">Sortear</button>
      </div>
      <div id="drawOut" class="out">Aguardando sorteio...</div>
    </section>

    <section class="panel">
      <h2>Auditoria NISQ vs. Von Neumann</h2>
      <p class="desc">1024 bits sob ruído simulado antes e depois do extrator.</p>
      <button onclick="runAudit()">Executar Auditoria</button>
      <div id="auditOut" class="out">Aguardando auditoria...</div>
    </section>

    <section class="panel full">
      <h2>Simulação de Monte Carlo para &pi; (400 pontos)</h2>
      <p class="desc">Comparação visual da distribuição espacial de pares (x, y) &isin; [0, 1]&sup2; entre o circuito quântico e o LCG clássico.</p>
      <button onclick="runMC()">Executar Monte Carlo (400 pontos)</button>
      <div id="mcStats" class="out">Aguardando simulação...</div>
      <div class="mc-grid">
        <div class="mc-box">
          <div class="cap">QRNG (Qiskit Hadamard)</div>
          <canvas id="cQrng" width="250" height="250"></canvas>
        </div>
        <div class="mc-box">
          <div class="cap">LCG Clássico (8 bits)</div>
          <canvas id="cLcg" width="250" height="250"></canvas>
        </div>
      </div>
    </section>
  </div>
</div>

<script>
async function post(url, body) {
  const r = await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  return r.json();
}
async function genKey() {
  const d = await post('/api/key', { bits: Number(document.getElementById('keyBits').value) });
  document.getElementById('keyOut').textContent = d.key;
}
async function genPwd() {
  const d = await post('/api/password', { length: Number(document.getElementById('pwdLen').value) });
  document.getElementById('pwdOut').textContent = d.password;
}
async function runDraw() {
  const items = document.getElementById('drawList').value.split(',').map(s=>s.trim()).filter(Boolean);
  const qty = Number(document.getElementById('drawQty').value);
  const d = await post('/api/draw', { items, qty });
  document.getElementById('drawOut').textContent = 'Selecionados: ' + d.winners.join(', ');
}
async function runAudit() {
  const d = await post('/api/audit', {});
  document.getElementById('auditOut').innerHTML =
    `<b>Bruto NISQ:</b> p(1)=${d.nisq_bruto.p1} | H=${d.nisq_bruto.entropia} | H&infin;=${d.nisq_bruto.min_entropia}<br>` +
    `<b>Pós-Von Neumann:</b> p(1)=${d.pos_von_neumann.p1} | H=${d.pos_von_neumann.entropia} | H&infin;=${d.pos_von_neumann.min_entropia}`;
}
function drawCanvas(id, data) {
  const c = document.getElementById(id), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(0, c.height, c.width, -Math.PI/2, 0);
  ctx.stroke();
  for (const [x, y, ok] of data.pontos) {
    ctx.fillStyle = ok ? '#0f766e' : '#c2410c';
    ctx.fillRect(x * c.width, (1 - y) * c.height, 3, 3);
  }
}
async function runMC() {
  const d = await post('/api/mc', {});
  drawCanvas('cQrng', d.qrng);
  drawCanvas('cLcg', d.lcg);
  document.getElementById('mcStats').textContent = `QRNG π ≈ ${d.qrng.pi_est}  |  LCG π ≈ ${d.lcg.pi_est}  (Real: 3.14159)`;
}
</script>
</body>
</html>
"""


class QRNGHandler(BaseHTTPRequestHandler):
    """Servidor HTTP local para o Dashboard Web QRNG."""

    def _send_json(self, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        raw = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/key":
            self._send_json({"key": gerar_chave_hex(int(body.get("bits", 256)))})
        elif self.path == "/api/password":
            self._send_json({"password": gerar_senha(int(body.get("length", 16)))})
        elif self.path == "/api/draw":
            self._send_json({"winners": sortear_itens(body.get("items", []), int(body.get("qty", 1)))})
        elif self.path == "/api/audit":
            self._send_json(auditoria_rapida(1024))
        elif self.path == "/api/mc":
            self._send_json(simular_monte_carlo_web(400))
        else:
            self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        return  # silencia logs de requisição no terminal


def iniciar_web(porta: int = 8000, abrir_navegador: bool = True) -> None:
    """Inicia o servidor web interativo do QRNG Lab."""
    server = HTTPServer(("127.0.0.1", porta), QRNGHandler)
    url = f"http://127.0.0.1:{porta}"
    print(f"QRNG Lab rodando em {url} (Ctrl+C para encerrar)")
    if abrir_navegador:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
        server.server_close()


def executar_demo() -> None:
    """Executa uma demonstração completa das funcionalidades da aplicação."""
    print("=== Demonstração da Aplicação QRNG (Qiskit AerSimulator) ===\n")
    print("1) Chave Criptográfica (256 bits + SHA-256):")
    print(f"   {gerar_chave_hex(256)}\n")

    print("2) Senha Segura (16 caracteres, amostragem por rejeição):")
    print(f"   {gerar_senha(16)}\n")

    participantes = ["Alice", "Bob", "Carlos", "Diana", "Eduardo", "Fernanda"]
    print(f"3) Sorteio sem viés (Fisher-Yates) entre {participantes}:")
    print(f"   Selecionados: {sortear_itens(participantes, quantidade=2)}\n")

    aud = auditoria_rapida(1024)
    print("4) Auditoria NISQ (1024 bits) — Antes vs. Depois do Extrator de Von Neumann:")
    print(f"   Bruto NISQ      -> p(1)={aud['nisq_bruto']['p1']} | H={aud['nisq_bruto']['entropia']} | H_inf={aud['nisq_bruto']['min_entropia']}")
    print(f"   Pós-Von Neumann -> p(1)={aud['pos_von_neumann']['p1']} | H={aud['pos_von_neumann']['entropia']} | H_inf={aud['pos_von_neumann']['min_entropia']}")


def menu_interativo() -> None:
    """Menu interativo no terminal."""
    while True:
        print("\n=== Gerador Quântico de Números Aleatórios (QRNG) ===")
        print("1. Gerar chave criptográfica (128 / 256 / 512 bits)")
        print("2. Gerar senha segura")
        print("3. Realizar sorteio justo")
        print("4. Auditoria NISQ + Extrator de Von Neumann (1024 bits)")
        print("5. Abrir Dashboard Web Interativo")
        print("0. Sair")
        opcao = input("Escolha uma opção: ").strip()

        if opcao == "1":
            bits = input("Tamanho em bits [128, 256, 512 — padrão 256]: ").strip()
            n_bits = int(bits) if bits in {"128", "256", "512"} else 256
            print(f"Chave ({n_bits} bits): {gerar_chave_hex(n_bits)}")
        elif opcao == "2":
            tam_str = input("Comprimento da senha [padrão 16]: ").strip()
            tam = int(tam_str) if tam_str.isdigit() and int(tam_str) > 0 else 16
            print(f"Senha gerada: {gerar_senha(tam)}")
        elif opcao == "3":
            bruto = input("Digite os itens separados por vírgula: ").strip()
            itens = [x.strip() for x in bruto.split(",") if x.strip()]
            if not itens:
                print("Nenhum item informado.")
                continue
            qtd_str = input("Quantos sortear? [padrão 1]: ").strip()
            qtd = int(qtd_str) if qtd_str.isdigit() and int(qtd_str) > 0 else 1
            print(f"Resultado do sorteio: {sortear_itens(itens, qtd)}")
        elif opcao == "4":
            aud = auditoria_rapida(1024)
            print(f"Bruto NISQ:      {aud['nisq_bruto']}")
            print(f"Pós-Von Neumann: {aud['pos_von_neumann']}")
        elif opcao == "5":
            iniciar_web()
        elif opcao == "0":
            print("Encerrando.")
            break
        else:
            print("Opção inválida.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aplicação prática de QRNG com Qiskit.")
    parser.add_argument("--demo", action="store_true", help="Executa demonstração automática no terminal.")
    parser.add_argument("--web", action="store_true", help="Inicia o Dashboard Web interativo.")
    parser.add_argument("--port", type=int, default=8000, help="Porta do Dashboard Web (padrão 8000).")
    args = parser.parse_args()

    if args.demo:
        executar_demo()
    elif args.web:
        iniciar_web(porta=args.port)
    else:
        menu_interativo()


if __name__ == "__main__":
    main()
