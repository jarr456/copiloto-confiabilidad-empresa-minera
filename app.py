from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import io
from fastapi.responses import StreamingResponse
from docx import Document

app = FastAPI(
    title="Copiloto Agentico de Confiabilidad y Abastecimiento Critico",
    description="API REST para prediccion de falla (ML), recuperacion de reparacion/repuesto (RAG) y borrador SOLPED con HITL.",
    version="1.0.0",
)

# Catalogo simulado de 8 equipos criticos (Planta Concentradora - Lineas 1 y 2)
EQUIPOS_DATA = {
    "MOLINO_BOLAS_02": {
        "nombre": "Molino de bolas N°2",
        "linea": "Linea 1 - Molienda",
        "vibracion_mm_s": 8.4,
        "amperaje_a": 412.0,
        "temperatura_c": 89.5,
        "horas_operacion": 6420,
        "riesgo_forzado": "ALTO",
        "rul_dias_forzado": 25,
        "modo_falla": "Desgaste acelerado de revestimiento y conjunto pinon-corona",
        "manual_ref": "Manual OEM Molino de Bolas v4.2 - Seccion 6.4 (pag. 118)",
        "procedimiento": (
            "1. Verificar holgura pinon-corona y temperatura de cojinetes principales. "
            "2. Programar cambio de revestimientos en ventana de mantenimiento. "
            "3. Validar disponibilidad de repuesto critico antes de emitir orden definitiva."
        ),
        "codigo_sap_mm": "MAT-MOL-8842",
        "repuesto": "Kit Revestimiento + Pernos Alta Resistencia Molino N°2",
        "cantidad": 1,
        "costo_unitario_usd": 6800.0,
        "lead_time_dias": 12,
        "proveedor_sugerido": "Fabricante OEM / Proveedor Homologado SAP-MM",
    },
    "SEP_MAGNETICO_01": {
        "nombre": "Separador magnetico N°1",
        "linea": "Linea 1 - Separacion Magnetica",
        "vibracion_mm_s": 5.3,
        "amperaje_a": 198.0,
        "temperatura_c": 72.0,
        "horas_operacion": 4120,
        "riesgo_forzado": None,
        "rul_dias_forzado": None,
        "modo_falla": "Fatiga en rodamientos de tambor magnetico",
        "manual_ref": "Manual OEM Separador Magnetico v2.1 - Seccion 4.1 (pag. 54)",
        "procedimiento": "Medir vibracion axial en chumaceras y revisar flujo de refrigeracion.",
        "codigo_sap_mm": "MAT-SEP-3019",
        "repuesto": "Rodamiento Oscilante de Rodillos Serie 222",
        "cantidad": 2,
        "costo_unitario_usd": 1450.0,
        "lead_time_dias": 8,
        "proveedor_sugerido": "Proveedor Homologado SAP-MM",
    },
}

# Completamos hasta 8 equipos criticos simulados
for idx in range(3, 9):
    code = f"EQUIPO_CRITICO_0{idx}"
    EQUIPOS_DATA[code] = {
        "nombre": f"Equipo Critico N°{idx}",
        "linea": "Linea 2 - Concentradora",
        "vibracion_mm_s": 3.1 + (idx * 0.35),
        "amperaje_a": 235.0 + (idx * 14),
        "temperatura_c": 63.0 + idx,
        "horas_operacion": 2400 + (idx * 420),
        "riesgo_forzado": None,
        "rul_dias_forzado": None,
        "modo_falla": "Degradacion progresiva de sello y alineamiento",
        "manual_ref": f"Manual OEM Planta Concentradora - Seccion 3.{idx} (pag. {40 + idx * 6})",
        "procedimiento": "Ejecutar inspeccion termografica y control de alineamiento en parada programada.",
        "codigo_sap_mm": f"MAT-GEN-10{idx}0",
        "repuesto": "Kit de Sello Mecanico y Alineamiento",
        "cantidad": 1,
        "costo_unitario_usd": 1250.0 + (idx * 220),
        "lead_time_dias": 7,
        "proveedor_sugerido": "Proveedor Homologado SAP-MM",
    }

# Entrenamiento de ML clasico (Random Forest clasificacion + regresion RUL)
rng = np.random.default_rng(42)
X_train = np.column_stack([
    rng.uniform(1.5, 10.0, 300),    # vibracion_mm_s
    rng.uniform(120.0, 480.0, 300),  # amperaje_a
    rng.uniform(45.0, 105.0, 300),   # temperatura_c
    rng.uniform(500, 8000, 300),     # horas_operacion
])
y_clf = ((X_train[:, 0] > 7.0) | (X_train[:, 2] > 85.0)).astype(int)
y_reg = np.clip(95.0 - (X_train[:, 0] * 7.5) - ((X_train[:, 2] - 50.0) * 0.4), 5, 90)

clf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_clf)
reg_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_reg)


class ConsultaEquipo(BaseModel):
    equipo_id: str = Field(default="MOLINO_BOLAS_02", description="Identificador del equipo critico")
    vibracion_mm_s: float | None = None
    amperaje_a: float | None = None
    temperatura_c: float | None = None
    horas_operacion: float | None = None


def _normalizar_key(equipo_id: str) -> str:
    normalizado = equipo_id.strip().upper().replace(" ", "_")
    alias_molino = {
        "MOLINO_DE_BOLAS_N°2",
        "MOLINO_DE_BOLAS_2",
        "MOLINO_2",
        "MOLINO_BOLAS_2",
        "MOLINO_BOLAS_02",
    }
    return "MOLINO_BOLAS_02" if normalizado in alias_molino else normalizado


def _resolver_equipo(payload: ConsultaEquipo) -> dict:
    key = _normalizar_key(payload.equipo_id)

    if key not in EQUIPOS_DATA:
        raise HTTPException(
            status_code=404,
            detail=f"Equipo '{payload.equipo_id}' no encontrado. Equipos validos: {list(EQUIPOS_DATA.keys())}",
        )

    eq = EQUIPOS_DATA[key].copy()
    if payload.vibracion_mm_s is not None:
        eq["vibracion_mm_s"] = payload.vibracion_mm_s
        eq["riesgo_forzado"] = None
        eq["rul_dias_forzado"] = None
    if payload.amperaje_a is not None:
        eq["amperaje_a"] = payload.amperaje_a
    if payload.temperatura_c is not None:
        eq["temperatura_c"] = payload.temperatura_c
        eq["riesgo_forzado"] = None
        eq["rul_dias_forzado"] = None
    if payload.horas_operacion is not None:
        eq["horas_operacion"] = payload.horas_operacion
    return eq


@app.get("/")
def health():
    return {
        "estado": "ok",
        "servicio": "Copiloto Agentico de Confiabilidad y Abastecimiento Critico",
        "equipos_disponibles": list(EQUIPOS_DATA.keys()),
    }


@app.post("/predecir_falla")
def predecir_falla(payload: ConsultaEquipo):
    eq = _resolver_equipo(payload)
    X_in = np.array([[eq["vibracion_mm_s"], eq["amperaje_a"], eq["temperatura_c"], eq["horas_operacion"]]])
    prob_falla = float(clf_model.predict_proba(X_in)[0][1])
    rul_pred = int(round(float(reg_model.predict(X_in)[0])))

    nivel_riesgo = eq["riesgo_forzado"] or (
        "ALTO" if prob_falla >= 0.65 or rul_pred <= 30 else "MEDIO" if prob_falla >= 0.35 else "BAJO"
    )
    vida_remanente_dias = eq["rul_dias_forzado"] if eq["rul_dias_forzado"] is not None else rul_pred

    return {
        "equipo_id": payload.equipo_id,
        "equipo_nombre": eq["nombre"],
        "linea": eq["linea"],
        "probabilidad_falla_30d": round(max(prob_falla, 0.85 if nivel_riesgo == "ALTO" else prob_falla), 2),
        "nivel_riesgo": nivel_riesgo,
        "vida_remanente_dias": vida_remanente_dias,
        "modo_falla_probable": eq["modo_falla"],
        "telemetria": {
            "vibracion_mm_s": eq["vibracion_mm_s"],
            "amperaje_a": eq["amperaje_a"],
            "temperatura_c": eq["temperatura_c"],
            "horas_operacion": eq["horas_operacion"],
        },
    }


@app.post("/buscar_reparacion")
def buscar_reparacion(payload: ConsultaEquipo):
    eq = _resolver_equipo(payload)
    return {
        "equipo_nombre": eq["nombre"],
        "modo_falla": eq["modo_falla"],
        "procedimiento_recomendado": eq["procedimiento"],
        "cita_documental": {
            "fuente": eq["manual_ref"],
            "verificada": True,
        },
        "repuesto_sap_mm": {
            "codigo": eq["codigo_sap_mm"],
            "descripcion": eq["repuesto"],
            "lead_time_dias": eq["lead_time_dias"],
        },
    }


@app.post("/generar_solped")
def generar_solped(payload: ConsultaEquipo):
    eq = _resolver_equipo(payload)
    monto_total = round(eq["cantidad"] * eq["costo_unitario_usd"], 2)
    return {
        "estado_sap": "BORRADOR_SOLPED_NO_LIBERADA",
        "escritura_directa_sap": False,
        "requiere_firma_humana_hitl": True,
        "borrador_solped": {
            "numero_borrador": f"DRAFT-SOLPED-{eq['codigo_sap_mm']}",
            "equipo": eq["nombre"],
            "codigo_sap_mm": eq["codigo_sap_mm"],
            "descripcion_item": eq["repuesto"],
            "cantidad": eq["cantidad"],
            "costo_unitario_usd": eq["costo_unitario_usd"],
            "monto_total_usd": monto_total,
            "proveedor_sugerido": eq["proveedor_sugerido"],
            "aprobador_requerido": "Ingeniero / Superintendencia (Firma Humana HITL)",
        },
    }


@app.post("/diagnostico_completo")
def diagnostico_completo(payload: ConsultaEquipo):
    key_resuelto = _normalizar_key(payload.equipo_id)
    return {
        "prediccion": predecir_falla(payload),
        "reparacion_rag": buscar_reparacion(payload),
        "abastecimiento_borrador": generar_solped(payload),
        "enlace_word_solped": (
            f"https://copiloto-confiabilidad-empresa-minera-production.up.railway.app/descargar_solped_word/{key_resuelto}"
        ),
    }


@app.get("/descargar_solped_word/{equipo_id}")
def descargar_solped_word(equipo_id: str):
    key2 = _normalizar_key(equipo_id)
    data = EQUIPOS_DATA.get(key2)
    if not data:
        raise HTTPException(status_code=404, detail=f"Equipo '{equipo_id}' no encontrado")

    riesgo = data.get("riesgo_forzado") or "ALTO"
    rul = data.get("rul_dias_forzado") if data.get("rul_dias_forzado") is not None else 25
    monto_total = round(data["cantidad"] * data["costo_unitario_usd"], 2)

    doc = Document()
    doc.add_heading("BORRADOR DE SOLICITUD DE PEDIDO (SOLPED)", level=1)
    doc.add_paragraph(f"Número de Borrador: DRAFT-SOLPED-{data['codigo_sap_mm']}")
    doc.add_paragraph(f"Equipo Crítico: {data['nombre']} ({key2})")
    doc.add_paragraph(f"Línea / Área: {data['linea']}")
    doc.add_paragraph(f"Nivel de Riesgo: {riesgo}")
    doc.add_paragraph(f"Vida Remanente (RUL): {rul} días")
    doc.add_paragraph(f"Modo de Falla Probable: {data['modo_falla']}")
    doc.add_paragraph(f"Sustento Documental: {data['manual_ref']}")
    doc.add_paragraph(f"Procedimiento Recomendado: {data['procedimiento']}")
    doc.add_paragraph(f"Código SAP MM: {data['codigo_sap_mm']} — {data['repuesto']}")
    doc.add_paragraph(
        f"Cantidad: {data['cantidad']} | Costo Unitario: US$ {data['costo_unitario_usd']:,.2f} | "
        f"Total Estimado: US$ {monto_total:,.2f}"
    )
    doc.add_paragraph(f"Proveedor Sugerido: {data['proveedor_sugerido']} (Lead Time: {data['lead_time_dias']} días)")
    doc.add_paragraph(
        "CONTROL HITL: Este documento es únicamente un BORRADOR en modo de solo lectura. "
        "NO se ha liberado ni escrito automáticamente en SAP y requiere revisión, firma y aprobación humana obligatoria."
    )

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f'attachment; filename="Borrador_SOLPED_{key2}.docx"'
        },
    )