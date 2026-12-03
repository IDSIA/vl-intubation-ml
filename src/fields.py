from typing import Literal
from dataclasses import dataclass, field

DTYPE_ID: str = "id"
DTYPE_BOOL: str = "bool"
DTYPE_CATEGORY: str = "category"
DTYPE_CHECKBOX: str = "checkbox"
DTYPE_TEXT: str = "text"
DTYPE_NUMBER: str = "number"
DTYPE_DATE_DMY: str = "date_dmy"
DTYPE_DATE_SECONDS_DMY: str = "datetime_seconds_dmy"


@dataclass
class FieldValue:
    value: int
    name: str


@dataclass
class FieldValueField:
    value: int
    field: str
    name: str


@dataclass
class Field:
    number: int
    name: str
    label: str
    field_type: str
    values: list[FieldValue | FieldValueField] = field(default_factory=list)
    collected_at: Literal["before", "during", "after"] = "before"
    vital: bool = False  # vital signs
    laboratory: bool = False  # laboratory analysis
    ignore: bool = False
    target: bool = False


@dataclass
class State:
    value: int
    name: str


@dataclass(frozen=True, eq=True)
class Variable:
    field_id: int
    name: str
    label: str
    dtype: str
    values: list[State]
    collected_at: Literal["before", "during", "after"]
    vital: bool = False
    laboratory: bool = False
    target: bool = False

    def before(self):
        return self.collected_at == "before"

    def during(self):
        return self.collected_at == "during"

    def after(self):
        return self.collected_at == "after"

    def map_dict(self) -> dict[float, str]:
        return {v.value: v.name for v in self.values}

    def map_dict_invert(self) -> dict[str, float]:
        return {v.name: v.value for v in self.values}

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, __value: object) -> bool:
        if isinstance(__value, str):
            return self.name == __value
        return False


FIELDS = [
    Field(1, "pid", "Patienten-ID", DTYPE_ID),
    Field(2, "heaven_id", "HEAVEN-Studien-ID", DTYPE_ID),
    Field(
        3,
        "gcs_status",
        "GC Status",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "Ausschluss"),
            FieldValue(1, "GC erteilt"),
            FieldValue(2, "GC geschickt"),
        ],
        ignore=True,
    ),
    Field(
        4,
        "gc_auschluss_information",
        "GC Auschluss Information",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Abgelehnt"),
            FieldValue(2, "Verstorben"),
            FieldValue(3, "Other"),
        ],
        ignore=True,
    ),
    Field(
        5,
        "gc_auschluss_other",
        "GC Uaschluss Other",
        DTYPE_TEXT,
        ignore=True,
    ),
    Field(
        6,
        "gcs_an_patient_datum",
        "GC Versanddatum",
        DTYPE_DATE_DMY,
        ignore=True,
    ),
    Field(
        7,
        "gcs_wartezeit",
        "Dauer in Tagen seit GC-Versand an Patienten",
        DTYPE_NUMBER,
        ignore=True,
    ),  # in days
    Field(
        8,
        "gcs_an_kas_zurueck",
        "Eintreffdatum des GC wieder in der KAS",
        DTYPE_DATE_DMY,
        ignore=True,
    ),
    Field(
        9,
        "gcs_status_nachgefragt",
        "GC Status nachRückfrage bei Patienten",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "Abgelehnt"),
            FieldValue(1, "Erteilt (via Antwort)"),
            FieldValue(2, "Erteilt (via Ablauf der 30 Tage-Frist)"),
        ],
        ignore=True,
    ),
    Field(
        10,
        "gcs_zeitdauer_insgesamt",
        "Zeitdauer zwischen GC-Versand und GC-Eintreffen",
        DTYPE_NUMBER,
        ignore=True,
    ),
    Field(
        11,
        "survival_24h",
        "Survival 24h",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "No"),
            FieldValue(1, "Yes"),
            FieldValue(99, "Unknown"),
        ],
        collected_at="after",
    ),
    # Field(12, "fid", DTYPE_ID),  # missing from data
    Field(
        13,
        "behandlung_start",
        "Behandlungsstart",
        DTYPE_DATE_SECONDS_DMY,
    ),
    Field(
        14,
        "alter",
        "Alter",
        DTYPE_NUMBER,
    ),
    Field(
        15,
        "geschlecht",
        "Geschlecht",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "mannlich"),
            FieldValue(2, "weiblich"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        16,
        "praemed_groesse",
        "Grösse",
        DTYPE_NUMBER,
    ),
    Field(
        17,
        "praemed_gewicht",
        "Gewicht",
        DTYPE_NUMBER,
    ),
    Field(
        18,
        "praemed_spo2",
        "SPO2",
        DTYPE_NUMBER,
    ),
    Field(
        19,
        "praemed_asa_klasse",
        "ASA-Klasse",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "1"),
            FieldValue(2, "2"),
            FieldValue(3, "3"),
            FieldValue(4, "4"),
            FieldValue(5, "5"),
            FieldValue(6, "6"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        20,
        "praemed_mallampati",
        "Mallampati",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "I"),
            FieldValue(2, "II"),
            FieldValue(3, "III"),
            FieldValue(4, "IV"),
            FieldValue(5, "nicht buerteilbar"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        21,
        "praemed_verminderte_reklination",
        "Verminderte Reklination",
        DTYPE_BOOL,
    ),
    Field(
        22,
        "praemed_moef_kleiner_4cm",
        "Möf kleiner 4 cm",
        DTYPE_BOOL,
    ),
    Field(
        23,
        "praemed_kurzer_hals",
        "Kurzer Hals",
        DTYPE_BOOL,
    ),
    Field(
        24,
        "praemed_tma_kleiner_6cm",
        "TMA kleiner 6 cm",
        DTYPE_BOOL,
    ),
    Field(
        25,
        "praemed_barttraeger",
        "Bartträger",
        DTYPE_BOOL,
    ),
    Field(
        26,
        "praemed_aspirationsgefahr",
        "Aspirationsgefahr",
        DTYPE_BOOL,
    ),
    Field(
        27,
        "praemed_zahnstatus_ok",
        "Zahnstatus OK?",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "CAVE"),
            FieldValue(1, "Yes"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        28,
        "praemed_zahnstatus_nicht_einsehbar",
        "Zahnstatus nicht einsehbar?",
        DTYPE_BOOL,
    ),
    Field(
        29,
        "praemed_zahnstatus_oben",
        "Zhanstatus oben",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Teilprothese"),
            FieldValue(2, "Vollprothese"),
            FieldValue(3, "Nein"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        30,
        "praemed_zahnstatus_unten",
        "Zhanstatus unten",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Teilprothese"),
            FieldValue(2, "Vollprothese"),
            FieldValue(3, "Nein"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        31,
        "praemed_resp_insuffizienz",
        "Respiratorische Insuffizienz",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "partiell"),
            FieldValue(2, "partiell mit präop O2 Therapie"),
            FieldValue(3, "global"),
            FieldValue(4, "global  mit präop O2 Therapie"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        32,
        "respi_insuffizie_na",
        "Respiratorische Insuffizienz Im Falle von NA",
        DTYPE_BOOL,
    ),
    Field(
        33,
        "praemed_patient_cave",
        "CAVE",
        DTYPE_TEXT,
    ),
    Field(
        34,
        "dringlichkeit",
        "Dringlichkeit",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Elektiv"),  # Regularly scheduled operation
            FieldValue(2, "Notfall 1"),  # Life-threatening disorder, immediate intervention necessary
            FieldValue(3, "Notfall 2"),  # Health risk if not operated/treated within 1-6 hrs.
            FieldValue(4, "Notfall 3"),  # Health hazard if not operated/treated within 6-12 hrs.
            FieldValue(5, "Notfall 4"),  # Health risk if not operated/treated within 24 hrs. postponable
            FieldValue(6, "Programm"),  # Without significant health risk within 24-72 hrs. postponable
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        35,
        "anaesthesieart",
        "Anästhesieart",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Allgemeinanåsthesie"),
            FieldValue(2, "Kombi nationsa näthesie"),
            FieldValue(3, "Regionalanästhesie"),
            FieldValue(4, "MAC/Stand by"),
            FieldValue(5, "Konsil"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        36,
        "haupteingriff_eingriff",
        "Haupteingriff: Eingriff",
        DTYPE_TEXT,
    ),
    Field(
        37,
        "haupteingriff_klinik",
        "Hauptenigriff: Klinik",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Anästhesie und Schmerztherapie"),
            FieldValue(2, "Angiologie / interv. Radiologie nicht Neuro"),
            FieldValue(3, "Augen"),
            FieldValue(4, "Gastroenterologie"),
            FieldValue(5, "Geburtshilfe"),
            FieldValue(6, "Gefässchirurgie "),
            FieldValue(7, "Gynäkologie"),
            FieldValue(8, "Hand"),
            FieldValue(9, "Herzchirurgie"),
            FieldValue(10, "HNO"),
            FieldValue(11, "Intensivmedizin"),
            FieldValue(12, "Kardiologie"),
            FieldValue(13, "Kinderchirurgie"),
            FieldValue(14, "Neurochirurgie"),
            FieldValue(15, "Neurologie"),
            FieldValue(16, "Neuroradiologie interventionell"),
            FieldValue(17, "Notfall"),
            FieldValue(18, "Onkologie"),
            FieldValue(19, "Orthopädie"),
            FieldValue(20, "Pädiatrie"),
            FieldValue(21, "Plastische / Wiederherstellungschirurgie"),
            FieldValue(22, "Pneumologie"),
            FieldValue(23, "Psychiatrie"),
            FieldValue(24, "Radiologie allgemein (diagnostisch)"),
            FieldValue(25, "Rheumatologie"),
            FieldValue(26, "Schädel Kiefer Gesicht"),
            FieldValue(27, "Strahlentherapie"),
            FieldValue(28, "Field Thoraxchirurgie"),
            FieldValue(29, "Urologie"),
            FieldValue(30, "Viszeralchirurgie"),
            FieldValue(31, "Zahnklinik"),
            FieldValue(32, "andere Klinik"),
        ],
    ),
    Field(
        38,
        "rea_eingriff",
        "REA oder Vitale Gefährdung ohne Herzmassage",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "REA bei Her-Kreislaufstillstand"),
            FieldValue(2, "REA bei Herz-KreislaufstilIstand interoperativ"),
            FieldValue(3, "Vitale Gefährdung ohne Herzmassage"),
            FieldValue(4, "keine"),
        ],
        collected_at="after",
    ),
    Field(
        39,
        "rea_beschrieb",
        "REA Beschrieb",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Intubation unter REA (au en)"),
            FieldValue(2, "REAintubations-assoziiert"),
        ],
    ),
    Field(
        40,
        "weitere_eingriffe",
        "Weitere Eingriffe",
        DTYPE_TEXT,
    ),
    Field(
        41,
        "funtion_der_ausf_hrenden_p",
        "Funtion der asuführenden Person (Intubation)",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Leitender Arztin/Spitalfacharz/in"),
            FieldValue(2, "Oberarzt/in "),
            FieldValue(3, "Assistenzarzt/in"),
            FieldValue(4, "Pflege"),
        ],
    ),
    Field(
        42,
        "erfahrungsjahre",
        "Erfahrungsjahre",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "1-4 Jahre"),
            FieldValue(2, ">5 Jahre"),
        ],
    ),
    Field(
        43,
        "erfahrungsjahre_aa",
        "Erfahrungsjahre AA",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "1-2 Jahre"),
            FieldValue(2, ">3-5 Jahre"),
        ],
    ),
    Field(
        44,
        "titel_pflege",
        "Titel",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Diplomiert"),
            FieldValue(2, "in Ausbildung"),
        ],
    ),
    Field(
        45,
        "einschaetzung_schwierig",  # exception before start of airway management
        "Einschätzung der Schwierigkeit",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Easy"),
            FieldValue(2, "Difficult"),
            FieldValue(3, "Not possible"),
        ],
        collected_at="after",
    ),
    Field(
        46,
        "effektive_schwierigkeit",  # rating after airway management
        "Effektive Schwierigkeit",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Easy"),
            FieldValue(2, "Difficult"),
            FieldValue(3, "Not possible"),
        ],
        collected_at="after",
        target=True,
    ),
    Field(
        47,
        "welche_heaven_kriterien",
        "Welche HEAVEN Kriterien",
        DTYPE_CHECKBOX,
        [
            FieldValueField(1, "welche_heaven_kriterien___1", "1 Hypoxemia"),  # Hypoxemia
            FieldValueField(2, "welche_heaven_kriterien___2", "2 Extremes of size"),  # Extremes of size
            FieldValueField(3, "welche_heaven_kriterien___3", "3 Anatomic"),  # Anatomic
            FieldValueField(4, "welche_heaven_kriterien___4", "4 Vomit/blood/fluid"),  # Vomit/blood/fluid
            FieldValueField(5, "welche_heaven_kriterien___5", "5 Exsanguination"),  # Exsanguination
            FieldValueField(6, "welche_heaven_kriterien___6", "6 Neck mobility"),  # Neck mobility
        ],
    ),
    Field(
        48,
        "zusatzaufwand_schwierige_intubation",
        "Zusatzaufwand: Schwierige Intubation",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        49,
        "zusatzaufwand_schwierige_intubation_grund",
        "Grund für Zusatzaufwand: Schwierige Intubation",
        DTYPE_TEXT,
        collected_at="after",
    ),
    Field(
        50,
        "kommentar_verlauf_behandlung",
        "Gab es einen Oder mehrere Kommentare zum Verlauf der Behandlung?",
        DTYPE_BOOL,
        collected_at="after",
        ignore=True,
    ),
    Field(
        51,
        "kommentar_verlauf_behandlung_text",
        "Kommentar(e) zum Verlauf der Behandlung (Freitext)",
        DTYPE_TEXT,
        collected_at="after",
    ),
    Field(
        52,
        "kommentar_verlauf_behandlung_text_abgeschnitten",
        "Gibt an, ob Kommentare abgeshnitten werden mussten",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        53,
        "atemwegsmanagement",
        "Atemwegsmanagement",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "Intubation oral"),
            FieldValue(2, "C.MACintosh"),
            FieldValue(3, "C-MAC DB"),
            FieldValue(4, "Doppellumentubus"),
            FieldValue(5, "Lasertubus"),
            FieldValue(6, "Tyreodektomie Tubus"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        54,
        "atemwegsmanagement_tubusgroesse",
        "Tubusgrösse (Atemwegsmanagement)",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "ID 8"),
            FieldValue(2, "ID 7"),
            FieldValue(3, "ID 6.5"),
            FieldValue(4, "ID 6"),
            FieldValue(5, "ID 5.5"),
            FieldValue(6, "ID 5"),
            FieldValue(7, "ID 4.5"),
            FieldValue(8, "ID 4"),
            FieldValue(9, "ID 3.5"),
            FieldValue(10, "ID 3"),
            FieldValue(11, "ID 2.5"),
            FieldValue(12, "ID 9"),
            FieldValue(13, "ID 10"),
            FieldValue(14, "DLT Nr. 35"),
            FieldValue(15, "DLT Nr. 37"),
            FieldValue(16, "DLT Nr. 39"),
            FieldValue(17, "DLT Nr. 41"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        55,
        "atemwegsmanagement_ob",
        "ohne Besonderheiten (Atemwegsmanagement)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        56,
        "atemwegsmanagement_in_situ",
        "in situ (Atemwegsmanagement)",
        DTYPE_BOOL,
    ),
    Field(
        57,
        "atemwegsmanagement_atemwegsmanager",
        "Atemwegsmanager:in",
        DTYPE_TEXT,
    ),  # TODO: NAME!!!
    Field(
        58,
        "atemwegsmanagement_assistent_oder_instruktor",
        "Assisten:in oder Instruktor:in (Atemwegsmanagement)",
        DTYPE_TEXT,
    ),  # NAME!!!
    Field(
        59,
        "atemwegmaske",
        "Atemwegsmaske",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "gut"),
            FieldValue(2, "mässig"),
            FieldValue(3, "schlecht"),
            FieldValue(99, "NA"),
        ],
        collected_at="during",
    ),
    Field(
        60,
        "atemweg_pogo_score",
        "POGO Score (Atemwegsmanagement)",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "0%"),
            FieldValue(2, "1%-25%"),
            FieldValue(3, "26%-50%"),
            FieldValue(4, "51%-75%"),
            FieldValue(5, ">75%"),
            FieldValue(99, "NA"),
        ],
        collected_at="during",
    ),
    Field(
        61,
        "atemweg_m_burp",
        "m. BURP",
        DTYPE_BOOL,
        collected_at="during",
    ),
    Field(
        62,
        "atemweg_anzahl_handwechsel",
        "Anzahl Handwechsel (Atemwegsmanagement)",
        DTYPE_CATEGORY,
        [
            FieldValue(1, "1"),
            FieldValue(2, "2"),
            FieldValue(3, ">2"),
            FieldValue(99, "NA"),
            FieldValue(100, "kein"),
        ],
        collected_at="after",
    ),
    Field(
        63,
        "atemweg_anzahl_atemwegsmanipulationen",
        # TODO: this is the number of trials
        "Anzahl Atemwegsmanipulationen (Atemwegsmanagement)",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "0"),
            FieldValue(1, "1"),
            FieldValue(2, "2"),
            FieldValue(3, "3"),
            FieldValue(4, "4"),
            FieldValue(5, "5"),
            FieldValue(6, ">5"),
            FieldValue(99, "NA"),
        ],
        collected_at="after",
    ),
    Field(
        64,
        "atemweg_apnoeische_oxygenierung",
        "apnoeische Oxygenierung (Atemwegsmanagement)",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "keine"),
            FieldValue(1, "low-flow"),
            FieldValue(2, "Thrive"),
            FieldValue(99, "NA"),
        ],
    ),
    Field(
        65,
        "atemweg_tubustiefe",
        "Tubustiefe (Atemwegsmanagement)",
        DTYPE_NUMBER,
        collected_at="after",
    ),
    Field(
        66,
        "atemweg_kein_zahnschaden",
        "kein Zahn- oder Weichteilschaden (Atemwegsmanagement)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        67,
        "atemweg_extubation_ob",
        "ohne Besonderhaiten (Extubation)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        68,
        "atemweg_extubation_guedel",
        "Güdel (Extubation)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        69,
        "atemweg_extubation_wendel",
        "Wendel (Extubation)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        70,
        "atemweg_extubation_cook_oral",
        "Cook oral (Extubation)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        71,
        "atemweg_extubation_cook_nasal",
        "Cook nasal (Extubation)",
        DTYPE_BOOL,
        collected_at="after",
    ),
    Field(
        72,
        "atemweg_material",
        "Atemweg Material",
        DTYPE_CHECKBOX,
        [
            FieldValueField(1, "atemweg_material___1", "AGT.Tubus Rusch"),
            FieldValueField(2, "atemweg_material___2", "COOK Hohlmandrin"),
            FieldValueField(3, "atemweg_material___3", "COOK soft tipped exchange catheter"),
            FieldValueField(4, "atemweg_material___4", "COOK staged extubation set"),
            FieldValueField(5, "atemweg_material___5", "Doppellumen -Tubus"),
            FieldValueField(6, "atemweg_material___6", "Führungsdraht (Tubus)"),
            FieldValueField(7, "atemweg_material___7", "Fiberoptik single use Ambu scope"),
            FieldValueField(8, "atemweg_material___8", "Jet Tubus (WEI JET)"),
            FieldValueField(9, "atemweg_material___9", "Frova Intubationskath CH 14"),
            FieldValueField(10, "atemweg_material___10", "Guedel geschlitzt"),
            FieldValueField(11, "atemweg_material___11", "Guedeltubus"),
            FieldValueField(12, "atemweg_material___12", "Laser Jet Tubus (Hunsacker)"),
            FieldValueField(13, "atemweg_material___13", "i-Gel"),
            FieldValueField(14, "atemweg_material___14", "LAMA Ambu AuraFLEX"),
            FieldValueField(15, "atemweg_material___15", "LAMA Arnbu Aura Gain"),
            FieldValueField(16, "atemweg_material___16", "LMA Fastrach single use"),
            FieldValueField(17, "atemweg_material___17", "Laryngektomietubus"),
            FieldValueField(18, "atemweg_material___18", "Laser Tubus"),
            FieldValueField(19, "atemweg_material___19", "Microlaryngeal Tubus"),
            FieldValueField(20, "atemweg_material___20", "Microcuff-Tubus"),
            FieldValueField(21, "atemweg_material___21", "Melker-Set"),
            FieldValueField(22, "atemweg_material___22", "RAE Microcuff"),
            FieldValueField(23, "atemweg_material___23", "Ravussin Koniotomie Kan?le"),
            FieldValueField(24, "atemweg_material___24", "S-Guide"),
            FieldValueField(25, "atemweg_material___25", "Spiralfedertubus"),
            FieldValueField(26, "atemweg_material___26", "Tubus Rijsch"),
            FieldValueField(27, "atemweg_material___27", "Tubus mit Mandrin"),
            FieldValueField(28, "atemweg_material___28", "Trachealkanüle m.Cuff"),
            FieldValueField(29, "atemweg_material___29", "Trachealkanüle Doppellumen Tracheopart"),
            FieldValueField(30, "atemweg_material___30", "Tubus zu IMA Fastrach"),
            FieldValueField(31, "atemweg_material___31", "Tubus o. Cuff (Sheridan)"),
            FieldValueField(32, "atemweg_material___32", "Tubus ocuff (Vygon)"),
            FieldValueField(33, "atemweg_material___33", "Tubus o.Cuff (Portex)"),
            FieldValueField(34, "atemweg_material___34", "Tyreodectomie.Tu bus (Verrechnung d. OP)"),
            FieldValueField(35, "atemweg_material___35", "Vivasight DL Tubus"),
            FieldValueField(36, "atemweg_material___36", "Vivasight SL Tubus"),
            FieldValueField(37, "atemweg_material___37", "wendl-Tubu"),
            FieldValueField(99, "atemweg_material___99", "NA"),
        ],
        collected_at="after",
    ),
    Field(
        73,
        "atemweg_intubation_zeitpunkt",
        "Zeitpunkt der Intubation",
        DTYPE_DATE_SECONDS_DMY,
    ),
    Field(
        74,
        "o2_l_min",
        "O2 L/Min",
        DTYPE_TEXT,
    ),  # TODO: ???
    Field(
        75,
        "vital_hf_min",
        "min. Wert von HF (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        76,
        "vital_hf_max",
        "max. Wert von HF (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        77,
        "vital_hf_median",
        "median Wert von HF (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        78,
        "vital_spo2_min",
        "min. Wert von SPO2 (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        79,
        "vital_spo2_max",
        "max. Wert von SPO2 (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        80,
        "vital_spo2_median",
        "median. Wert von SPO2 (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        81,
        "vital_nibp_systolic_min",
        "min. Wert von NIBP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        82,
        "vital_nibp_systolic_max",
        "max. Wert von NIBP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        83,
        "vital_nibp_systolic_median",
        "median Wert von NIBP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        84,
        "vital_nibp_mean_min",
        "min. Wert NIBP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        85,
        "vital_nibp_mean_max",
        "max. Wert NIBP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        86,
        "vital_nibp_mean_median",
        "median Wert NIBP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        87,
        "vital_nibp_diastolic_min",
        "min. Wert NIBP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        88,
        "vital_nibp_diastolic_max",
        "max. Wert NIBP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        89,
        "vital_nibp_diastolic_median",
        "median Wert NIBP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        90,
        "vital_abp_systolic_min",
        "min. Wert ABP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        91,
        "vital_abp_systolic_max",
        "max. Wert ABP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        92,
        "vital_abp_systolic_median",
        "median Wert ABP systolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        93,
        "vital_abp_mean_min",
        "min. Wert ABP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        94,
        "vital_abp_mean_max",
        "max. Wert ABP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        95,
        "vital_abp_mean_median",
        "median Wert ABP mean (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        96,
        "vital_abp_diastolic_min",
        "min. Wert ABP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        97,
        "vital_abp_diastolic_max",
        "max. Wert ABP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        98,
        "vital_abp_diastolic_median",
        "median Wert ABP diastolic (vital)",
        DTYPE_NUMBER,
        vital=True,
    ),
    Field(
        99,
        "labor_po2_min",
        "min. Laborwert von pO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        100,
        "labor_po2_max",
        "max. Laborwert von pO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        101,
        "labor_po2_median",
        "median Laborwert von pO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        102,
        "labor_pco2_min",
        "min. Laborwert von pCO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        103,
        "labor_pco2_max",
        "max. Laborwert von pCO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        104,
        "labor_pco2_median",
        "median Laborwert von pCO2 (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        105,
        "labor_haemoglobin_min",
        "min. Laborwert von Hämoglobin (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        106,
        "labor_haemoglobin_max",
        "max. Laborwert von Hämoglobin (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        107,
        "labor_haemoglobin_median",
        "median Laborwert von Hämoglobin (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        108,
        "labor_haemoglobin_oxymetrie_min",
        "min. Laborwert von Hämoglobin-Oxymetrie (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        109,
        "labor_haemoglobin_oxymetrie_max",
        "max. Laborwert von Hämoglobin-Oxymetrie (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        110,
        "labor_haemoglobin_oxymetrie_median",
        "median Laborwert von Hämoglobin-Oxymetrie (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        111,
        "labor_kreatinin_p_min",
        "min. Laborwert von Kreatinin-P (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        112,
        "labor_kreatinin_p_max",
        "max. Laborwert von Kreatinin-P (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        113,
        "labor_kreatinin_p_median",
        "median Laborwert von Kreatinin-P (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        114,
        "labor_kreatinin_abl_min",
        "min. Laborwert von Kreatinin-ABL (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        115,
        "labor_kreatinin_abl_max",
        "max. Laborwert von Kreatinin-ABL (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        116,
        "labor_kreatinin_abl_median",
        "median Laborwert von Kreatinin-ABL (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        117,
        "labor_egfr_min",
        "min. Laborwert von eGFR nach CKD-EPI (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        118,
        "labor_egfr_max",
        "max. Laborwert von eGFR nach CKD-EPI (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        119,
        "labor_egfr_median",
        "median Laborwert von eGFR nach CKD-EPI (labor)",
        DTYPE_NUMBER,
        laboratory=True,
    ),
    Field(
        120,
        "first_admission",
        "1st Admission",
        DTYPE_CHECKBOX,
        [
            FieldValueField(1, "first_admission___1", "PACU"),
            FieldValueField(2, "first_admission___2", "IPS"),
            FieldValueField(3, "first_admission___3", "IMC"),
            FieldValueField(4, "first_admission___4", "Other"),
            FieldValueField(5, "first_admission___5", "Dead"),
        ],
        collected_at="after",
    ),
    Field(
        121,
        "anaesthesie_relevante",
        "Anästhesie relevante Komplicationen",
        DTYPE_CHECKBOX,
        [
            FieldValueField(1, "anaesthesie_relevante_kompl___1", "Heiserkeit"),
            FieldValueField(2, "anaesthesie_relevante_kompl___2", "Re-Intubation"),
            FieldValueField(3, "anaesthesie_relevante_kompl___3", "Zahnschäden"),
            FieldValueField(4, "anaesthesie_relevante_kompl___4", "Blutung / Verletzung Mund"),
            FieldValueField(5, "anaesthesie_relevante_kompl___5", "keine"),
        ],
        collected_at="after",
    ),
    Field(
        122,
        "heaven_complete",
        "Complete?",
        DTYPE_CATEGORY,
        [
            FieldValue(0, "Incomplete"),
            FieldValue(1, "Unverified"),
            FieldValue(2, "Complete"),
        ],
        ignore=True,
    ),
]

FIELDS_BY_ID: dict[int, Field] = {f.number: f for f in FIELDS}

VARIABLES: dict[str, Variable] = dict()
VARIABLE_LIST_BOOLS: list[str] = list()
VARIABLE_LIST_NUMERIC: list[str] = list()
VARIABLE_LIST_CATEGORY: list[str] = list()

VARIABLE_LIST_BEFORE: list[str] = list()
VARIABLE_LIST_DURING: list[str] = list()
VARIABLE_LIST_AFTER: list[str] = list()

VARIABLE_LIST_FEATURES: list[str] = list()  # all features
VARIABLE_LIST_FEATURES_BEFORE: list[str] = list()  # only before features
VARIABLE_LIST_FEATURES_DURING: list[str] = list()  # only during features
VARIABLE_LIST_FEATURES_AFTER: list[str] = list()  # only after features
VARIABLE_LIST_FEATURES_HEAVEN: list[str] = list()  # only HEAVEN features

VARIABLE_FROM_NAME: dict[str, Variable] = dict()
VARIABLE_NAME_TO_SHORTLABEL: dict[str, str] = dict()
VARIABLE_NAME_TO_LABEL: dict[str, str] = dict()


def _add_variable(v: Variable) -> None:
    name = v.name

    # register variable by name
    VARIABLES[name] = v

    # register variable name to label...
    VARIABLE_NAME_TO_LABEL[name] = v.label
    # ...and reverse
    VARIABLE_FROM_NAME[name] = v

    VARIABLE_NAME_TO_SHORTLABEL[name] = v.label

    if v.dtype == DTYPE_BOOL:
        VARIABLE_LIST_BOOLS.append(name)

    if v.dtype == DTYPE_NUMBER:
        VARIABLE_LIST_NUMERIC.append(name)

    if v.dtype == DTYPE_CATEGORY:
        VARIABLE_LIST_CATEGORY.append(name)
        for x in v.values:
            n = f"{name}_{x.value}"
            # register explosion for categories
            VARIABLE_FROM_NAME[n] = v
            VARIABLE_NAME_TO_LABEL[n] = f"{v.label} {x.name}"
            VARIABLE_NAME_TO_SHORTLABEL[n] = f"{v.label} {x.name}"

    if v.before():
        VARIABLE_LIST_BEFORE.append(name)
    if v.during():
        VARIABLE_LIST_DURING.append(name)
    if v.after():
        VARIABLE_LIST_AFTER.append(name)

    if v.vital:
        v_name, label = "", ""
        if "nibp" in name:
            v_name = name.replace("nibp_", "")
            label = v.label.replace("von NIBP ", "")

        if "abp" in name:
            v_name = name.replace("abp_", "")
            label = v.label.replace("ABP ", "")

        if v_name and label:
            # register boolean label
            VARIABLE_NAME_TO_SHORTLABEL[v_name] = label
            VARIABLE_NAME_TO_LABEL[v_name] = label
            VARIABLE_FROM_NAME[v_name] = v

    if v.laboratory:
        if name.endswith("_min"):
            # register boolean label
            n = name[:-4]
            VARIABLE_NAME_TO_SHORTLABEL[n] = v.label[5:]
            VARIABLE_NAME_TO_LABEL[n] = v.label
            VARIABLE_FROM_NAME[n] = v

    # define features:
    if v.dtype in (
        DTYPE_BOOL,
        DTYPE_CATEGORY,
        DTYPE_CHECKBOX,
        DTYPE_NUMBER,
    ):
        if v.before():
            VARIABLE_LIST_FEATURES_BEFORE.append(name)
        if v.during():
            VARIABLE_LIST_FEATURES_DURING.append(name)
        if v.after():
            VARIABLE_LIST_FEATURES_AFTER.append(name)
        if "heaven" in name:
            VARIABLE_LIST_FEATURES_HEAVEN.append(name)

        if not v.after():
            VARIABLE_LIST_FEATURES.append(name)


for f in FIELDS:
    vals = []

    if f.ignore:
        continue

    if f.number == 60:  # POGO score
        _add_variable(
            Variable(
                field_id=f.number,
                name=f.name,
                label=f.label,
                dtype=DTYPE_NUMBER,
                values=vals,
                collected_at=f.collected_at,
                vital=f.vital,
                laboratory=f.laboratory,
                target=f.target,
            )
        )

        continue

    if f.field_type == DTYPE_CHECKBOX:
        for v in f.values:
            assert isinstance(v, FieldValueField)
            _add_variable(
                Variable(
                    field_id=f.number,
                    name=v.field,
                    label=f"{f.label} {v.name}",
                    dtype=DTYPE_BOOL,
                    values=[
                        State(0, "No"),
                        State(1, "Yes"),
                    ],
                    collected_at=f.collected_at,
                    vital=f.vital,
                    laboratory=f.laboratory,
                    target=f.target,
                )
            )

    else:
        if f.field_type == DTYPE_CATEGORY:
            for v in f.values:
                vals.append(State(v.value, v.name))

        if f.field_type == DTYPE_BOOL:
            vals.append(State(0, "No"))
            vals.append(State(1, "Yes"))

        _add_variable(
            Variable(
                field_id=f.number,
                name=f.name,
                label=f.label,
                dtype=f.field_type,
                values=vals,
                collected_at=f.collected_at,
                vital=f.vital,
                laboratory=f.laboratory,
                target=f.target,
            )
        )

TARGET = VARIABLES[FIELDS_BY_ID[46].name]
