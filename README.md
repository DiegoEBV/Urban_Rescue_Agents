# Sistema Multiagente de Rescate y Respuesta ante Desastres Urbanos
**Topics in Computer Science — Trabajo Final, Alternativa 2** (inspirado en RoboCup Rescue)

Este repositorio contiene un sistema multiagente abierto y descentralizado en Python. Diez agentes de campo heterogéneos (remoción de escombros, ambulancias y brigadas contra incendios) y cuatro coordinadores de sector toman decisiones secuenciales bajo incertidumbre, observabilidad parcial, réplicas sísmicas y comunicaciones con pérdidas.

Componentes:
- **Modelo:** un Dec-POMDP, que se aproxima de forma explícita mediante (i) una creencia bayesiana factorizada por celda, (ii) un MDP local de navegación resuelto con **Value Iteration** (también se implementó Policy Iteration para validarlo), (iii) asignación con **FIPA-Contract-Net** y (iv) agentes **híbridos estilo InteRRaP** estructurados con el patrón **JADE en Python** (`HostAgent`, `DFService`, `ACLMessage`/`Performative` y `Behaviours`) visto en clase.
- **Visualización:** visor **3D interactivo en PyGame** (`--3d`, con cámara orbital, haces visuales FIPA-ACL, modo creencia bayesiana `V` e inspector de agente), tablero en vivo con Matplotlib (`--gui`) y modo consola (`--console`).
- **Validación:** 35 pruebas automáticas y experimentos reproducibles con semillas fijas.

---

## 1. Estructura
```text
urban_multiagent_rescue/
├── main.py                      # simulación individual: --3d | --gui | --console | --save
├── config.py                    # TODOS los parámetros (SimConfig) + DEMO_CONFIG
├── src/
│   ├── environment/  urban_map.py · disaster_events.py · simulation.py
│   ├── agents/       behaviours.py · host_agent.py · base_agent.py · rubble_agent.py · ambulance_agent.py · fire_agent.py · sector_coordinator.py
│   ├── algorithms/   value_iteration.py (VI + PI) · belief_state.py (Bayes) · planning.py (BFS, riesgo, planificador)
│   ├── communication/ acl.py (FIPA-ACL, DFService, VisualRadioBeam) · messages.py (bus con pérdidas) · contract_net.py
│   ├── visualization/ engine3d.py (visor 3D PyGame) · hud.py (HUD + consola ACL) · dashboard.py (Matplotlib, MP4/GIF, ASCII)
│   └── metrics/      performance.py
├── experiments/  run_baselines.py · run_sensitivity.py · run_vi_analysis.py · run_priority.py · make_figures.py · run_all.py
├── tests/        test_system.py   (35 pruebas)
├── results/      data/ (CSV/JSON)  figures/ (PNG)  logs/ (JSONL, salidas)
├── demo/         demo.mp4 + capturas demo_t*.png
├── paper/        paper.tex · paper.pdf · tables/
└── docs/         mathematical_model.md · architecture.md
```

## 2. Arquitectura (resumen)
- **Entorno:** grilla de 25×25 con calles cada 4 celdas, 2 hospitales y 3 depósitos. Incluye escombros, fuego estocástico (crecimiento, propagación y consumo de combustible), civiles con salud decreciente y réplicas Bernoulli(λ) que bloquean calles, encienden edificios, averían agentes, levantan polvo (menos visibilidad y más ruido) y provocan interferencia (30% de pérdida de mensajes).
- **Agentes de campo** (`BaseAgent`), organizados en tres capas:
  - capa reactiva, con las reglas R1 (evacuar réplica), R2 (alejarse de fuego intenso), R3 (vía bloqueada encontrada: pedir despeje o despejar) y R4 (congestión);
  - capa cooperativa (Contract-Net, propuestas propias y compromiso tentativo);
  - capa deliberativa (creencia b_t, objetivo por γ^η·U y Value Iteration).
- **Coordinadores de sector:** cada uno mantiene su propia creencia, sólo con lo que le reportan, y actúa como manager CNP de su sector. También retransmiten observaciones, forman un Directory Facilitator federado y escalan entre sectores. **No** acceden al estado verdadero.
- **Políticas para experimentar:**
  - `hybrid`: la propuesta;
  - `nocoord`: ablación sin comunicación;
  - `reactive`: alternativa A;
  - `oracle`: alternativa B, un MDP con estado verdadero y asignación central, que sirve **sólo como referencia**.

Más detalle en `docs/architecture.md` y `docs/mathematical_model.md`.

## 3. Tecnologías y requisitos
- Python ≥ 3.10 (probado con 3.13), NumPy, SciPy, Matplotlib, NetworkX y Pytest.
- Opcional: `ffmpeg` para exportar `.mp4`. Sin él se puede usar `.gif`.
- Hardware: cualquier portátil. Un episodio híbrido de 250 pasos tarda unos 4–5 s en un núcleo.

## 4. Instalación
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                     # 35 passed
```

## 5. Ejecución
```bash
python main.py --demo --3d                   # DEMOSTRACIÓN 3D interactiva (PyGame + HUD FIPA-ACL)
python main.py --demo --gui                  # DEMOSTRACIÓN 2D en vivo (ventana Matplotlib)
python main.py --demo --console              # respaldo por consola (ASCII)
python main.py --demo --save demo/demo.mp4   # exporta video + capturas + log JSONL
python main.py --policy reactive --seed 3    # un episodio con otra política; imprime métricas
python main.py --demo --gamma 0.5 --3d       # mismo escenario 3D con agentes miopes
```

Controles del visor 3D (`--3d`): `Espacio` pausar/reanudar, `N` avanzar un paso, `Tab` cambiar agente inspeccionado, `V` alternar vista Verdad / Creencia bayesiana $b_t$, `1–4` presets de cámara, arrastrar/flechas para orbitar, rueda para zoom, `+/-` velocidad, `T` disparar una réplica sísmica en vivo y `R` reiniciar.
Cada ejecución guarda el log de eventos en `results/logs/episode_<política>_seed<semilla>.jsonl`. Ese log registra, entre otros, `aftershock`, `cfp`, `task_awarded`, `agent_commit`, `blocked_route`, `request_received`, `cleared`, `extinguished`, `civilian_loaded` y `civilian_rescued`.

## 6. Configuración de escenarios
Todos los parámetros están en `config.py` (`SimConfig`). Desde la línea de comandos se pueden cambiar `--seed`, `--policy`, `--gamma`, `--noise`, `--horizon` y `--aftershock-rate`. Para otros escenarios, edita `SimConfig` o crea uno con `SimConfig(...).with_(...)`:
- número de agentes por rol;
- número de civiles;
- fracción inicial de bloqueos;
- parámetros del fuego;
- réplicas programadas `scripted_aftershocks=((t, fila, col, radio),)`.

## 7. Experimentos
```bash
python experiments/run_all.py        # todo (≈40 min con 2 núcleos)
# o por partes:
python experiments/run_baselines.py      # 4 políticas × 30 semillas pareadas
python experiments/run_sensitivity.py    # γ, ruido ε, tasa de réplicas, tamaño de equipo (20 semillas/nivel)
python experiments/run_vi_analysis.py    # convergencia VI vs γ y validación VI ≡ PI
python experiments/run_priority.py       # AHP + matriz de priorización + Monte Carlo + diagrama causal
python experiments/make_figures.py       # figuras y tablas LaTeX a partir de results/data
```
Las semillas son fijas (`SEEDS = 1000…1029`) y cada simulación usa seis generadores independientes. Así, el estado inicial y las réplicas son **idénticos entre políticas**, lo que permite comparaciones pareadas.

## 8. Resultados
- `results/data/`: un CSV por experimento, resúmenes JSON con media, desviación estándar e IC95%, pruebas pareadas, series de tiempo, análisis de VI y matriz de priorización.
- `results/figures/`: `fig_baselines.png`, `fig_timeseries.png`, `fig_sensitivity.png`, `fig_entropy.png` y `causal_diagram.png`.
- `paper/tables/`: tablas LaTeX generadas automáticamente.

Resultado principal (30 semillas pareadas, media ± IC95%):

| Política | Rescatados (de 20) |
|---|---|
| A reactiva | 4.83 ± 0.89 |
| C sin coordinación | 11.37 ± 1.23 |
| **C híbrida (propuesta)** | **12.97 ± 1.06** |
| B oráculo MDP (referencia) | 15.20 ± 0.72 |

Lectura:
- C supera a A con p < 0.001 y a la ablación con p = 0.0025 (t pareada).
- C alcanza alrededor del 85% del oráculo.
- Costos: C despeja menos vías que la ablación, el área quemada sigue siendo mayor que en el oráculo, y C necesita más cómputo y mensajes.

Ver el paper, Sección VIII, y `results/data/baselines_summary.json`.

## 9. Pruebas
`python -m pytest -q` ejecuta las 35 pruebas. Cubren:
- inicialización y topología;
- creación de los cuatro roles;
- reproducibilidad;
- propagación y consumo del fuego;
- bloqueos y efectos de las réplicas, incluida la réplica programada de la demo;
- muerte de civiles;
- acciones válidas (moverse contra escombros, limpiar, rescatar y descargar, extinguir, reabastecer);
- capacidad de celda;
- Bayes en forma cerrada y convergencia de la creencia;
- efecto del ruido sobre la entropía;
- convergencia de VI, equivalencia VI ≡ PI y efecto de γ;
- BFS;
- bus con retardo y pérdida;
- ciclo completo de Contract-Net y unicidad de la adjudicación;
- que el coordinador no sea omnisciente;
- la capa reactiva ante una réplica;
- la gestión de combustible;
- episodios completos con las cuatro políticas;
- despliegue del `HostAgent` y registro en el `DFService`, y comportamientos JADE de cada agente;
- trazas visuales FIPA-ACL con réplica manual y proyección de la cámara 3D.

## 10. Limitaciones conocidas
- **No se resuelve el Dec-POMDP exacto**, porque es NEXP-completo. La política es ε-óptima sólo para el MDP local de navegación de cada agente. La asignación es una heurística de mercado (Contract-Net).
- La creencia factorizada ignora las correlaciones espaciales entre celdas.
- El oráculo (B) usa una asignación voraz centralizada. Es una referencia con información total, **no** una cota óptima global.
- El mapa es una grilla sintética (no hay GIS ni tráfico civil). La simulación es sincrónica y la comunicación tiene un retardo fijo de 1 paso.
- Las utilidades y los pesos de recompensa se calibraron a mano y están documentados. En la priorización, C4 se midió para 6 variables; los demás puntajes son juicio experto.
- JADE/FIPA en Java (opcional en el enunciado) no se incluyó: los actos FIPA se emulan con mensajes estructurados en Python.
- La GUI interactiva requiere un backend gráfico de Matplotlib. En servidores sin pantalla, usa `--console` o `--save`.
- El PDF del paper usa una plantilla `article` con formato IEEE (dos columnas, Times, secciones en numeración romana), porque `IEEEtran.cls` no estaba disponible en el entorno de compilación. `paper.tex` se puede migrar a IEEEtran sin cambios de contenido.
