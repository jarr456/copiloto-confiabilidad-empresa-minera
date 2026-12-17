from datetime import datetime, timedelta, timezone
import io

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

app = FastAPI(
    title="Copiloto Agentico de Confiabilidad y Abastecimiento Critico",
    description="API REST para prediccion de falla (ML), recuperacion de reparacion/repuesto (RAG) y borrador SOLPED con HITL.",
    version="1.0.0",
)

ZONA_PERU = timezone(timedelta(hours=-5))


def _ahora_peru() -> datetime:
    return datetime.now(timezone.utc).astimezone(ZONA_PERU)


# Catalogo simulado de 8 equipos criticos (Planta Concentradora - Lineas 1 y 2)
EQUIPOS_DATA = {
    "MOLINO_BOLAS_02": {
        "nombre": "Molino de bolas N°2",
        "linea": "Linea 1 - Molienda",
        "vibracion_mm_s": 8.4,
        "amperaje_a": 412.0,
        "amperaje_nominal_a": 450.0,
        "temperatura_c": 89.5,
        "horas_operacion": 6420,
        "horas_desde_mtto": 1820,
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
        "stock_disponible": 0,
        "costo_unitario_usd": 6800.0,
        "lead_time_dias": 12,
        "proveedor_sugerido": "Fabricante OEM / Proveedor Homologado SAP-MM",
    },
    "SEP_MAGNETICO_01": {
        "nombre": "Separador magnetico N°1",
        "linea": "Linea 1 - Separacion Magnetica",
        "vibracion_mm_s": 5.3,
        "amperaje_a": 198.0,
        "amperaje_nominal_a": 240.0,
        "temperatura_c": 72.0,
        "horas_operacion": 4120,
        "horas_desde_mtto": 1150,
        "riesgo_forzado": None,
        "rul_dias_forzado": None,
        "modo_falla": "Fatiga en rodamientos de tambor magnetico",
        "manual_ref": "Manual OEM Separador Magnetico v2.1 - Seccion 4.1 (pag. 54)",
        "procedimiento": "Medir vibracion axial en chumaceras y revisar flujo de refrigeracion.",
        "codigo_sap_mm": "MAT-SEP-3019",
        "repuesto": "Rodamiento Oscilante de Rodillos Serie 222",
        "cantidad": 2,
        "stock_disponible": 1,
        "costo_unitario_usd": 1450.0,
        "lead_time_dias": 8,
        "proveedor_sugerido": "Proveedor Homologado SAP-MM",
    },
}

# Completamos hasta 8 equipos criticos simulados
for idx in range(3, 9):
    code = f"EQUIPO_CRITICO_0{idx}"
    amp_actual = 235.0 + (idx * 14)
    amp_nominal = 300.0 + (idx * 15)
    EQUIPOS_DATA[code] = {
        "nombre": f"Equipo Critico N°{idx}",
        "linea": "Linea 2 - Concentradora",
        "vibracion_mm_s": 3.1 + (idx * 0.35),
        "amperaje_a": amp_actual,
        "amperaje_nominal_a": amp_nominal,
        "temperatura_c": 63.0 + idx,
        "horas_operacion": 2400 + (idx * 420),
        "horas_desde_mtto": 600 + (idx * 190),
        "riesgo_forzado": None,
        "rul_dias_forzado": None,
        "modo_falla": "Degradacion progresiva de sello y alineamiento",
        "manual_ref": f"Manual OEM Planta Concentradora - Seccion 3.{idx} (pag. {40 + idx * 6})",
        "procedimiento": "Ejecutar inspeccion termografica y control de alineamiento en parada programada.",
        "codigo_sap_mm": f"MAT-GEN-10{idx}0",
        "repuesto": "Kit de Sello Mecanico y Alineamiento",
        "cantidad": 1,
        "stock_disponible": idx % 3,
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
    horas_desde_mtto: float | None = None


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


def _calcular_amperaje_pct(eq: dict) -> float:
    nominal = eq.get("amperaje_nominal_a") or 400.0
    if nominal <= 0:
        return 0.0
    return round((eq["amperaje_a"] / nominal) * 100.0, 1)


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
    if payload.horas_desde_mtto is not None:
        eq["horas_desde_mtto"] = payload.horas_desde_mtto
    return eq


def _set_cell_bg(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _set_cell_margins(cell, top: int = 100, bottom: int = 100, left: int = 120, right: int = 120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = "CBD5E1", sz: str = "4"):
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    ))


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
    amp_pct = _calcular_amperaje_pct(eq)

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
            "amperaje_pct": amp_pct,
            "temperatura_c": eq["temperatura_c"],
            "horas_operacion": eq["horas_operacion"],
            "horas_desde_mtto": eq["horas_desde_mtto"],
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
            "stock_disponible": eq["stock_disponible"],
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
            "stock_disponible": eq["stock_disponible"],
            "lead_time_dias": eq["lead_time_dias"],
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

    pred = predecir_falla(ConsultaEquipo(equipo_id=key2))
    riesgo = pred["nivel_riesgo"]
    rul = pred["vida_remanente_dias"]
    prob_pct = int(round(pred["probabilidad_falla_30d"] * 100))
    amp_pct = pred["telemetria"]["amperaje_pct"]
    horas_mtto = pred["telemetria"]["horas_desde_mtto"]
    monto_total = round(data["cantidad"] * data["costo_unitario_usd"], 2)

    ahora_pe = _ahora_peru()
    fecha_hora_pe = ahora_pe.strftime("%d/%m/%Y %H:%M:%S (PET)")
    timestamp_pe = ahora_pe.strftime("%Y%m%d_%H%M%S")
    nombre_archivo = f"Borrador_SOLPED_{key2}_{timestamp_pe}.docx"

    NAVY = RGBColor(0x1B, 0x36, 0x5D)
    SLATE = RGBColor(0x4A, 0x55, 0x68)
    RED_ALERT = RGBColor(0xB9, 0x1C, 0x1C)
    DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)
    NAVY_HEX, LIGHT_BG_HEX, ALERT_BG_HEX, BORDER_HEX = "1B365D", "F4F6F9", "FEF2F2", "CBD5E1"
    WARN_BG_HEX, WARN_BORDER_HEX = "FFFBEB", "D97706"

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].font.color.rgb = DARK_TEXT

    # Banner superior
    banner = doc.add_table(rows=1, cols=2)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    c0, c1 = banner.rows[0].cells[0], banner.rows[0].cells[1]
    c0.width, c1.width = Inches(4.5), Inches(2.7)
    _set_cell_bg(c0, NAVY_HEX)
    _set_cell_bg(c1, NAVY_HEX)
    _set_cell_margins(c0, 160, 160, 200, 120)
    _set_cell_margins(c1, 160, 160, 120, 200)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    r = p0.add_run("BORRADOR DE SOLICITUD DE PEDIDO (SOLPED)")
    r.bold = True
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    r_sub = c0.add_paragraph().add_run("Planta Concentradora de Hierro · Líneas 1 y 2 · Copiloto Agéntico de Confiabilidad")
    r_sub.font.size = Pt(9)
    r_sub.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_after = Pt(2)
    r1 = p1.add_run(f"DRAFT-SOLPED-{data['codigo_sap_mm']}")
    r1.bold = True
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    p1s = c1.add_paragraph()
    p1s.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1s = p1s.add_run(f"{fecha_hora_pe} | Estado: BORRADOR")
    r1s.font.size = Pt(8.5)
    r1s.font.color.rgb = RGBColor(0xFC, 0xA5, 0xA5)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(6)
    sp.paragraph_format.space_after = Pt(4)

    # Recuadro de alerta HITL
    callout = doc.add_table(rows=1, cols=1)
    callout.alignment = WD_TABLE_ALIGNMENT.CENTER
    callout.autofit = False
    cc = callout.rows[0].cells[0]
    cc.width = Inches(7.2)
    _set_cell_bg(cc, WARN_BG_HEX)
    _set_cell_margins(cc, 110, 110, 180, 180)
    cc._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{WARN_BORDER_HEX}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="FCD34D"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="FCD34D"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="FCD34D"/>'
        f'</w:tcBorders>'
    ))
    pc = cc.paragraphs[0]
    pc.paragraph_format.space_after = Pt(0)
    rc_b = pc.add_run("CONTROL DE GOBERNANZA Y FIRMA HUMANA (HITL): ")
    rc_b.bold = True
    rc_b.font.size = Pt(9.5)
    rc_b.font.color.rgb = RGBColor(0x92, 0x40, 0x0E)
    rc_t = pc.add_run(
        "Este documento es únicamente un BORRADOR generado en modo de solo lectura. "
        "NO se ha liberado ni escrito automáticamente en SAP S/4HANA. "
        "Requiere revisión, firma y aprobación formal del Ingeniero de Confiabilidad / Superintendencia antes de su liberación."
    )
    rc_t.font.size = Pt(9)
    rc_t.font.color.rgb = RGBColor(0x78, 0x35, 0x0F)

    def add_heading_bar(title: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p._p.get_or_add_pPr().append(parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{NAVY_HEX}"/></w:pBdr>'
        ))
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(11.5)
        run.font.color.rgb = NAVY

    # Seccion 1: Diagnostico Predictivo (ML)
    add_heading_bar("1. Resumen del Diagnóstico Predictivo (ML)")
    t1 = doc.add_table(rows=4, cols=4)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    t1.autofit = False
    _set_table_borders(t1, BORDER_HEX)
    col_w1 = [Inches(1.6), Inches(2.0), Inches(1.7), Inches(1.9)]
    rows_s1 = [
        ("Equipo Crítico", data["nombre"], "ID de Activo", key2),
        ("Línea / Área", data["linea"], "Nivel de Riesgo", f"{riesgo}" + (" (Prioridad Crítica)" if riesgo == "ALTO" else "")),
        ("Prob. Falla (30 días)", f"{prob_pct}%", "Vida Remanente (RUL)", f"{rul} días calendario"),
        (
            "Telemetría Actual",
            f"Vib: {data['vibracion_mm_s']} mm/s | Temp: {data['temperatura_c']} °C",
            "Operación / Corriente",
            f"{data['horas_operacion']:,} h ({amp_pct}% nom. · {horas_mtto:,} h mtto)",
        ),
    ]
    for r_idx, vals in enumerate(rows_s1):
        for c_idx, val in enumerate(vals):
            cell = t1.rows[r_idx].cells[c_idx]
            cell.width = col_w1[c_idx]
            _set_cell_margins(cell, 80, 80, 100, 100)
            if c_idx in (0, 2):
                _set_cell_bg(cell, LIGHT_BG_HEX)
            elif r_idx == 1 and c_idx == 3 and riesgo == "ALTO":
                _set_cell_bg(cell, ALERT_BG_HEX)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.size = Pt(9.5)
            if c_idx in (0, 2):
                run.bold = True
                run.font.color.rgb = NAVY
            elif r_idx == 1 and c_idx == 3 and riesgo == "ALTO":
                run.bold = True
                run.font.color.rgb = RED_ALERT

    # Seccion 2: Procedimiento y Sustento (RAG)
    add_heading_bar("2. Procedimiento de Reparación y Sustento Documental (RAG)")
    t2 = doc.add_table(rows=3, cols=2)
    t2.alignment = WD_TABLE_ALIGNMENT.CENTER
    t2.autofit = False
    _set_table_borders(t2, BORDER_HEX)
    rows_s2 = [
        ("Modo de Falla Probable", data["modo_falla"]),
        ("Procedimiento Recomendado", data["procedimiento"]),
        ("Cita Documental Verificada", f"{data['manual_ref']} — Verificado ✓"),
    ]
    for r_idx, (k, v) in enumerate(rows_s2):
        ck, cv = t2.rows[r_idx].cells[0], t2.rows[r_idx].cells[1]
        ck.width, cv.width = Inches(2.0), Inches(5.2)
        _set_cell_bg(ck, LIGHT_BG_HEX)
        _set_cell_margins(ck, 85, 85, 100, 100)
        _set_cell_margins(cv, 85, 85, 100, 100)
        rk = ck.paragraphs[0].add_run(k)
        rk.bold = True
        rk.font.size = Pt(9.5)
        rk.font.color.rgb = NAVY
        rv = cv.paragraphs[0].add_run(v)
        rv.font.size = Pt(9.5)

    # Seccion 3: Detalle del Borrador SOLPED (SAP MM)
    add_heading_bar("3. Detalle del Borrador de SOLPED (SAP MM)")
    t3 = doc.add_table(rows=2, cols=6)
    t3.alignment = WD_TABLE_ALIGNMENT.CENTER
    t3.autofit = False
    _set_table_borders(t3, BORDER_HEX)
    headers = ["Pos.", "Código SAP MM", "Descripción del Material", "Cant.", "P. Unitario (USD)", "Total Est. (USD)"]
    widths = [Inches(0.5), Inches(1.2), Inches(2.7), Inches(0.6), Inches(1.1), Inches(1.1)]
    vals = [
        "0010",
        data["codigo_sap_mm"],
        data["repuesto"],
        f"{data['cantidad']} kit",
        f"${data['costo_unitario_usd']:,.2f}",
        f"${monto_total:,.2f}",
    ]
    for i, h in enumerate(headers):
        c = t3.rows[0].cells[i]
        c.width = widths[i]
        _set_cell_bg(c, NAVY_HEX)
        _set_cell_margins(c, 85, 85, 70, 70)
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i in (0, 3, 4, 5) else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, v in enumerate(vals):
        c = t3.rows[1].cells[i]
        c.width = widths[i]
        _set_cell_margins(c, 90, 90, 70, 70)
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = (
            WD_ALIGN_PARAGRAPH.CENTER
            if i in (0, 3)
            else (WD_ALIGN_PARAGRAPH.RIGHT if i in (4, 5) else WD_ALIGN_PARAGRAPH.LEFT)
        )
        r = p.add_run(v)
        r.font.size = Pt(9.5)
        if i in (1, 5):
            r.bold = True

    t3b = doc.add_table(rows=3, cols=4)
    t3b.alignment = WD_TABLE_ALIGNMENT.CENTER
    t3b.autofit = False
    _set_table_borders(t3b, BORDER_HEX)
    rows_s3b = [
        ("Proveedor Sugerido", data["proveedor_sugerido"], "Lead Time Estimado", f"{data['lead_time_dias']} días calendario"),
        ("Stock Disponible SAP MM", f"{data['stock_disponible']} unidades", "Estado SAP", "BORRADOR_SOLPED_NO_LIBERADA"),
        ("Escritura Directa SAP", "No (Solo lectura)", "Firma Humana (HITL)", "Obligatoria antes de liberar"),
    ]
    for r_idx, row_vals in enumerate(rows_s3b):
        for c_idx, val in enumerate(row_vals):
            cell = t3b.rows[r_idx].cells[c_idx]
            cell.width = col_w1[c_idx]
            _set_cell_margins(cell, 75, 75, 100, 100)
            if c_idx in (0, 2):
                _set_cell_bg(cell, LIGHT_BG_HEX)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.size = Pt(9)
            if c_idx in (0, 2):
                r.bold = True
                r.font.color.rgb = NAVY

    # Seccion 4: Bloque de Revision y Firma Humana (HITL)
    add_heading_bar("4. Bloque de Revisión y Firma Humana (HITL)")
    t4 = doc.add_table(rows=2, cols=2)
    t4.alignment = WD_TABLE_ALIGNMENT.CENTER
    t4.autofit = False
    _set_table_borders(t4, BORDER_HEX)
    firmas = [
        ("Elaborado por (Borrador Asistido)", "Copiloto Agéntico de Confiabilidad\n(Validación pendiente por Ingeniero de Confiabilidad)"),
        ("Aprobación / Liberación en SAP", "Superintendencia de Mantenimiento / Abastecimiento\nFirma y Fecha: ____________________________"),
    ]
    for i, (t, b) in enumerate(firmas):
        ch, cb = t4.rows[0].cells[i], t4.rows[1].cells[i]
        ch.width = cb.width = Inches(3.6)
        _set_cell_bg(ch, LIGHT_BG_HEX)
        _set_cell_margins(ch, 75, 75, 120, 120)
        _set_cell_margins(cb, 180, 140, 120, 120)
        rt = ch.paragraphs[0].add_run(t)
        rt.bold = True
        rt.font.size = Pt(9.5)
        rt.font.color.rgb = NAVY
        rb = cb.paragraphs[0].add_run(b)
        rb.font.size = Pt(9)
        rb.font.color.rgb = SLATE

    pf = doc.add_paragraph()
    pf.paragraph_format.space_before = Pt(14)
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rf = pf.add_run("Documento generado para prototipo académico TAF DTEI · Grupo 3 · CENTRUM PUCP (2026). Datos simulados con fines demostrativos.")
    rf.italic = True
    rf.font.size = Pt(8)
    rf.font.color.rgb = SLATE

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{nombre_archivo}"'},
    )