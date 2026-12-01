# Arquitectura del sistema (AEIO / VOWELS)

```
                ┌──────────────────────── Organización (4 sectores) ───────────────────────┐
                │   C0 ◄──────► C1        Coordinadores de sector: creencia propia,        │
                │    ▲  ╲      ╱ ▲        Directory Facilitator federado, manager CNP,     │
                │    │    ╲  ╱   │        retransmisión de observaciones, escalamiento     │
                │   C2 ◄──────► C3        inter-sector (ronda ≥1 de CFP a todo el rol)     │
                └────▲───────────▲─────────────────────────────────────────────────────────┘
                     │ INFORM / CFP / PROPOSE / ACCEPT / AGREE / DONE / FAILURE / REQUEST
     ┌───────────────┴───────────────┐   (bus asíncrono, retardo 1 paso, pérdida 5%→30%)
     │  Agente de campo híbrido      │
     │ ┌───────────────────────────┐ │
     │ │ Capa reactiva  (R1–R4)    │◄┼── percepción local ruidosa (radio 3, ε)
     │ ├───────────────────────────┤ │
     │ │ Capa cooperativa (CNP)    │ │
     │ ├───────────────────────────┤ │
     │ │ Capa deliberativa         │ │   creencia b_t (Bayes) → objetivo (γ^η U)
     │ │  VI sobre MDP local       │ │   → Value Iteration → acción
     │ └───────────────────────────┘ │
     └───────────────────────────────┘
                     │ acciones
     ┌───────────────▼────────────────────────────────────────────┐
     │ Entorno estocástico (grilla 25×25): calles, manzanas,       │
     │ escombros, fuego, civiles, hospitales, depósitos, réplicas  │
     └─────────────────────────────────────────────────────────────┘
```

## A — Agentes
| Rol | Clase | Objetivo | Percepción | Acciones | Recursos / límites |
|---|---|---|---|---|---|
| Remoción de escombros | `RubbleAgent` | maximizar transitabilidad útil | radio 3 | mover, limpiar(c), reabastecer | combustible 160; 1 u/paso |
| Ambulancia | `AmbulanceAgent` | maximizar civiles entregados vivos | radio 3, salud observada | mover, excavar/cargar, descargar, reabastecer | capacidad 1; combustible 160 |
| Brigada | `FireAgent` | minimizar área quemada y amenaza a civiles | radio 3, intensidad | mover, extinguir (alcance 2), reabastecer | agua 15; p=0.85 |
| Coordinador de sector | `SectorCoordinator` | asignar tareas de su sector, difundir información | sólo mensajes | CFP, ACCEPT/REJECT, CANCEL, retransmitir | sin acceso al estado verdadero |

Arquitectura interna (InteRRaP-like + patrón JADE en Python, `behaviours.py`, `host_agent.py`, `base_agent.py`):
- `HostAgent` despliega los 10 agentes de campo y los 4 coordinadores y los registra en `DFService` (páginas amarillas por rol y sector).
- Cada agente de campo encapsula sus capas en `Behaviours` cíclicos (`CooperativeCNPBehaviour`, `ReactiveSafetyBehaviour`, `DeliberativeVIBehaviour`) y cada coordinador ejecuta `CoordinatorCNPBehaviour`.
- Reglas reactivas R1 (evacuar réplica), R2 (fuego intenso), R3 (vía bloqueada encontrada → solicitar despeje / despejar), R4 (congestión persistente → maniobra lateral). Arbitraje por subsunción: si una regla se dispara, reemplaza la acción deliberativa de ese paso.

## E — Entorno
Grilla 25×25, calles cada 4 celdas (manzanas 3×3), 2 hospitales, 3 depósitos. Dinámica estocástica en `disaster_events.py`. Accesible parcialmente, no determinista, dinámico, discreto, multiagente.

## I — Interacciones
Performativas FIPA-ACL (`messages.py`): `inform`, `request`, `cfp`, `propose`, `refuse`, `accept-proposal`, `reject-proposal`, `agree`, `inform-done`, `failure`, `cancel`. Protocolo Contract-Net (`contract_net.py`) con extensión de **propuesta no solicitada** (el agente ofrece por objetivos que su propia creencia detecta; el coordinador adjudica sólo si la tarea está libre) y **compromiso tentativo** mientras llega la respuesta. Resolución de conflictos: unicidad de adjudicación por tarea, `FAILURE(busy)` + reapertura, temporizadores de `agree` (4 pasos) y de ejecución (60 pasos), exclusión temporal de agentes que fallaron.

## O — Organización
4 sectores (cuadrantes). Normas: (1) cada coordinador sólo crea y adjudica tareas de su sector; (2) ronda 0 de CFP a agentes disponibles del sector, ronda ≥1 a todos los del rol (escalamiento); (3) solicitudes (`request`) de otro sector se reenvían al coordinador responsable; (4) los coordinadores intercambian registro de agentes y lotes de observaciones (DF federado). No hay un nodo central: la caída de un coordinador afecta sólo a la adjudicación de su sector; los agentes conservan autonomía (exploración por entropía, propuestas propias).
