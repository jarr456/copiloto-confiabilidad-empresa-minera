# Copiloto Agéntico de Confiabilidad y Abastecimiento Crítico

**Trabajo Aplicativo Final (TAF) – Curso DTEI | CENTRUM PUCP (Grupo 3)**

Este repositorio contiene el prototipo funcional del backend (API REST + modelo predictivo + catálogo de reparación y repuestos) que demuestra el patrón **Modelo → API → Agente** propuesto en el caso de negocio.

---

## Arquitectura del Prototipo

* **Backend y Modelo:** Python + FastAPI + `scikit-learn` (Random Forest para clasificación de riesgo de falla y regresión de vida remanente – RUL).
* **Repositorio:** GitHub (`jarr456/copiloto-confiabilidad-empresa-minera`).
* **Nube:** Railway.
* **Frontend (Agente):** Microsoft Copilot Studio publicado en Microsoft Teams.

---

## Endpoints Disponibles

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Health check del servicio y lista de equipos críticos disponibles. |
| `POST` | `/predecir_falla` | Calcula la probabilidad de falla a 30 días, nivel de riesgo y vida remanente (RUL). |
| `POST` | `/buscar_reparacion` | Recupera el modo de falla, procedimiento sugerido y cita al manual OEM con código SAP MM. |
| `POST` | `/generar_solped` | Genera un **borrador de SOLPED** (`BORRADOR_SOLPED_NO_LIBERADA`) sin escritura directa en SAP. |
| `POST` | `/diagnostico_completo` | Ejecuta el flujo completo en una sola llamada: **predecir → reparar → borrador SOLPED**. |

---

## Caso de Demostración (Ejemplo de Payload)

Consulta para el **Molino de bolas N°2** (`riesgo ALTO`, `25 días de vida remanente`, borrador de SOLPED por `US$ 6,800`):

```json
{
  "equipo_id": "MOLINO_BOLAS_02"
}
```

---

## Gobernanza y Seguridad (HITL)

* **Solo lectura en SAP:** el servicio no libera órdenes ni compras automáticamente.
* **Firma humana obligatoria (HITL):** todo borrador de SOLPED generado queda en estado pendiente de aprobación por el Ingeniero de Confiabilidad / Superintendencia.
* **Datos simulados:** el prototipo utiliza telemetría y catálogos simulados de 8 equipos críticos con fines académicos.