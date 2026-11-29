# Modelo matemático (correspondencia teoría ↔ código)

Este documento fija la formalización usada en el informe y señala **dónde** está implementado cada elemento.

## 1. Modelo global: Dec-POMDP

El problema completo se modela como un Dec-POMDP (Bernstein et al., 2002):

$$\mathcal{M}=\langle I,S,\{A_i\},T,R,\{\Omega_i\},O,\gamma\rangle$$

| Elemento | Definición en el sistema | Código |
|---|---|---|
| $I$ | 10 agentes de campo (3 remoción, 4 ambulancias, 3 brigadas) + 4 coordinadores (no actúan físicamente) | `simulation.py::_build_agents` |
| $S$ | $s=(\mathbf{x}^{blk},\mathbf{u}^{rub},\mathbf{f},\mathbf{q},\{c_j\},\{p_i,\phi_i,w_i,\ell_i,\tau_i\},\mathbf{d},\kappa)$: escombros por calle, intensidad de fuego y combustible por edificio, civiles (posición, salud, enterramiento, estado), agentes (posición, combustible, agua, carga, tarea), zonas de peligro y temporizadores de polvo/interferencia | `disaster_events.py::World` |
| $A_i$ | Común: {N,S,O,E,Quedarse, Reabastecer, actos comunicativos}. Remoción: Limpiar$(c)$. Ambulancia: Excavar/Cargar$(c)$, Descargar. Brigada: Extinguir$(c)$ (alcance Chebyshev 2) | `base_agent.py`, `*_agent.py`, `simulation.py::_execute` |
| $T$ | Producto de: (i) transición de agentes (movimiento con prob. de deslizamiento 0.05, bloqueado si hay escombro, capacidad 2 por celda), (ii) fuego: crece con $p_g=0.08$, se propaga a vecinos con $p_s k$ y a distancia 2 con $p_{far} k$, consume combustible $k$/paso, (iii) civiles: $h_{t+1}=h_t-\delta\mu-1.5k$, (iv) réplicas Bernoulli($\lambda$) con radio $\in[3,5]$ | `disaster_events.py` |
| $R$ | $R_t=100\,N^{resc}_t-100\,N^{muerte}_t+10\,N^{ext}_t-5\,N^{quem}_t+1\,N^{desp}_t-0.05\,F_t$ (escala "equivalente-vida": 1 vida = 100) | `simulation.py` (constantes `R_*`) |
| $\Omega_i$ | Para cada celda en el radio sensor (3; 2 con polvo): $o^{blk},o^{civ},o^{fire}\in\{0,1\}$, salud observada $h+\mathcal N(0,5)$ e intensidad | `simulation.py::observe` |
| $O$ | $P(o^{blk}=1\mid x=1)=1-\varepsilon$, $P(o^{blk}=1\mid x=0)=\varepsilon$; civiles $1-\varepsilon$ / $\varepsilon/3$; fuego $1-\varepsilon/2$ / $\varepsilon/6$; $\varepsilon$ se reduce a la mitad en celdas adyacentes y aumenta 0.10 con polvo | `belief_state.py::likelihoods` |
| $\gamma$ | 0.95 por defecto; se estudia $\{0.5,0.9,0.95,0.99\}$ | `config.py` |

**Complejidad.** El Dec-POMDP de horizonte finito es NEXP-completo incluso con 2 agentes (Bernstein et al., 2002); el POMDP de horizonte finito es PSPACE-completo (Papadimitriou y Tsitsiklis, 1987). Con $N=625$ celdas, $|S|$ crece como $2^{|calles|}\cdot 4^{|edificios|}\cdot\ldots$, por lo que una solución exacta es intratable. **No se resuelve el Dec-POMDP exacto**: se usa la aproximación de la sección 3.

## 2. Creencia factorizada y actualización bayesiana

Cada agente mantiene una creencia factorizada por celda y variable binaria $X\in\{blk,civ,fire\}$:

$$b_t(s)\approx\prod_{c}\;b^{blk}_t(c)\,b^{civ}_t(c)\,b^{fire}_t(c).$$

Para cada factor se aplica exactamente la regla de Bayes del POMDP:

$$b_{t+1}(x')=\eta\,O(o_{t+1}\mid x')\sum_{x\in\{0,1\}}T(x'\mid x)\,b_t(x).$$

* Predicción: $b^{blk-}=b+(1-b)h_{blk}$, con $h_{blk}=\lambda p_{blk}\pi\bar r^2/N$; $b^{fire-}=b+(1-b)\min(0.5,2p_s\sum_{n\in\mathcal N(c)}b^{fire}(n)\hat k(n)/3)$; civiles estáticos.
* Corrección: `bayes_binary` (vectorizada).
* Prior: $b^{blk}_0=0.15$ (fracción inicial de bloqueos), $b^{civ}_0=N_{civ}/|\text{bordes}|$, $b^{fire}_0=3/|\text{edificios}|$.
* Incertidumbre: $H(b)=\sum_c\sum_X \mathcal H(b^X(c))$ bits (`entropy`).
* Las observaciones de otros agentes (retransmitidas por los coordinadores) se fusionan con la misma regla, deduplicadas por identificador de lote para no contar dos veces la misma evidencia.

## 3. Aproximación computacional adoptada (lo que realmente se resuelve)

1. **Factorización** de la creencia (sección 2).
2. **Descomposición por tareas**: la asignación agente–tarea se resuelve con Contract-Net (subasta de primer precio con ofertas $\gamma^{\hat\eta}U$).
3. **MDP local de navegación** por agente, resuelto con **Value Iteration**:
   * $S_i$: celdas transitables; $A_i$: 4 movimientos + quedarse.
   * $T_i(n\mid s,a)=(1-\text{slip})(1-b^{blk}(n))$, si falla permanece en $s$.
   * $r(s,a)=-c-\lambda_h h(n)\,p(n)$; $V(g)=R_{goal}=100$ (absorbente).
   * Parada: $\|V_{k+1}-V_k\|_\infty<\epsilon(1-\gamma)/2\gamma$ con $\epsilon=0.5$ ⇒ política voraz $\epsilon$-óptima **para el MDP local** (no para el Dec-POMDP global).
   * Inicialización pesimista $V_0=-c/(1-\gamma)$.
   * Replanificación si cambia el objetivo, cada 15 pasos o si una celda de la ruta cae a $p<0.5$.
4. **Policy Iteration** implementada para validar (pruebas y `run_vi_analysis.py`): coincide con VI.

## 4. Funciones de utilidad de tareas

* Rescate: $U=50\,b^{civ}\,P_s\,(1+(100-\hat h)/100)+5$, con $P_s=\sigma((\hat h/\hat\delta-(\hat\eta+2+1.2\,d_{hosp}))/10)$.
* Extinción: $U=b^{fire}(20\hat k+50\,[\text{civil amenazado}]+5\,n_{comb}/4)+30\,n_{sol}$.
* Despeje: $U=b^{blk}(5+15\,n_{sol}+10\,[\text{cerca de víctima/fuego}])$.
* Oferta Contract-Net: $\text{bid}=\gamma^{\hat\eta}U$, $\hat\eta$ = distancia BFS sobre la creencia (1.5×Manhattan si no hay ruta creída).

## 5. Interpretación de γ

$\gamma$ aparece en (i) el VI local (horizonte efectivo $\approx 1/(1-\gamma)$) y (ii) las ofertas $\gamma^{\hat\eta}U$. Con $\gamma=0.5$ y $\epsilon=0.5$ el VI se detiene en ~9 iteraciones y las celdas a más de ~8 pasos del objetivo quedan sin gradiente de valor (ver `results/data/vi_analysis.json`).

## 6. Métricas

| Métrica | Definición | Unidad |
|---|---|---|
| Rescatados | $\lvert\{j: \text{estado}_j=\text{rescatado}\}\rvert$ (entregado vivo en hospital) | civiles |
| Tasa de supervivencia | rescatados / $N_{civ}$ | % |
| Tiempo medio de rescate | $\overline{t^{resc}_j}$ sobre rescatados | pasos |
| Tiempo de respuesta | $\overline{t^{contacto}_j-t^{detección}_j}$ (detección = primera observación positiva verdadera de cualquier agente) | pasos |
| Incendios extinguidos | número de veces que un foco llega a intensidad 0 por acción | focos |
| Celdas afectadas | edificios que ardieron alguna vez | celdas |
| Vías despejadas | celdas cuyo escombro llegó a 0 | celdas |
| Misiones completadas | rescates + extinciones + despejes | — |
| Combustible | $\sum_i$ combustible consumido | unidades |
| Conflictos | intentos de entrar a una celda llena (congestión) | eventos |
| Recompensa acumulada | $\sum_t R_t$ | eq.-vida×100 |
| Latencia de decisión | tiempo de pared medio de `decide()` por agente-paso | ms |
