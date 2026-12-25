"""Actionable agronomic recommendations for all 38 PlantVillage classes."""

from __future__ import annotations

RECOMMENDATIONS: dict[str, dict[str, str]] = {
    "Apple___Apple_scab": {
        "severity": "Moderate–High",
        "pathogen": "Fungus (Venturia inaequalis)",
        "action": "Apply a protective fungicide such as captan, myclobutanil, or sulfur before wet periods and prune infected shoots.",
        "prevention": "Rake and destroy fallen leaves in autumn, improve canopy airflow, and plant scab-resistant apple cultivars.",
    },
    "Apple___Black_rot": {
        "severity": "High",
        "pathogen": "Fungus (Botryosphaeria obtusa)",
        "action": "Prune out dead wood, cankers, and mummified fruit; apply captan or thiophanate-methyl fungicide during early season.",
        "prevention": "Remove nearby wild host debris, avoid tree stress/wounds, and sanitize pruning tools between cuts.",
    },
    "Apple___Cedar_apple_rust": {
        "severity": "Moderate",
        "pathogen": "Fungus (Gymnosporangium juniperi-virginianae)",
        "action": "Apply myclobutanil, propiconazole, or mancozeb starting at pink bud stage and repeat per label during spring rains.",
        "prevention": "Remove nearby eastern red cedar/juniper hosts if feasible or choose rust-resistant apple varieties.",
    },
    "Apple___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue routine orchard scouting, balanced fertilization, and proper irrigation.",
        "prevention": "Maintain annual pruning for airflow and monitor leaves weekly during warm, humid weather.",
    },
    "Blueberry___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Keep soil acidic (pH 4.5–5.5) and maintain even mulch moisture.",
        "prevention": "Scout periodically for powdery mildew or mummy berry during bloom and wet spring weeks.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "severity": "Moderate",
        "pathogen": "Fungus (Podosphaera clandestina)",
        "action": "Apply wettable sulfur, potassium bicarbonate, or myclobutanil at first sign of white powdery leaf growth.",
        "prevention": "Avoid excessive nitrogen fertilization, prune dense canopy interiors, and avoid overhead evening watering.",
    },
    "Cherry_(including_sour)___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Maintain regular watering, balanced nutrients, and seasonal pruning.",
        "prevention": "Remove fallen leaf litter each autumn to reduce overwintering fungal spores.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "severity": "High",
        "pathogen": "Fungus (Cercospora zeae-maydis)",
        "action": "Apply a strobilurin or triazole fungicide (e.g., azoxystrobin or propiconazole) if lesions reach near the ear leaf before tasseling.",
        "prevention": "Rotate out of corn for 1–2 years, manage crop residue, and plant resistant hybrids.",
    },
    "Corn_(maize)___Common_rust_": {
        "severity": "Low–Moderate",
        "pathogen": "Fungus (Puccinia sorghi)",
        "action": "Usually minor in field corn; apply a registered fungicide (azoxystrobin/propiconazole) only if pustules spread rapidly on sweet corn or early whorls.",
        "prevention": "Use rust-resistant hybrids and plant early to avoid peak mid-summer rust spore loads.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "severity": "High",
        "pathogen": "Fungus (Exserohilum turcicum)",
        "action": "Apply foliar fungicide (pyraclostrobin, azoxystrobin, or propiconazole) if cigar-shaped lesions appear before or during silking.",
        "prevention": "Select resistant hybrids, rotate crops, and bury or decompose infected corn residue.",
    },
    "Corn_(maize)___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue routine field monitoring through tasseling and grain fill.",
        "prevention": "Maintain balanced nitrogen/potassium levels and good field drainage.",
    },
    "Grape___Black_rot": {
        "severity": "High",
        "pathogen": "Fungus (Guignardia bidwellii)",
        "action": "Remove mummified berries and infected shoots; apply mancozeb, captan, or myclobutanil from bud break through fruit set.",
        "prevention": "Prune for open canopy airflow, train vines off the ground, and clear fallen debris in winter.",
    },
    "Grape___Esca_(Black_Measles)": {
        "severity": "High",
        "pathogen": "Fungal complex (Phaeomoniella, Phaeoacremonium, Fomitiporia)",
        "action": "No curative chemical exists; prune out severely affected cordons/wood well below discolored tissue and destroy debris.",
        "prevention": "Protect large pruning wounds with sealant, prune during dry weather, and avoid vine stress.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "severity": "Moderate",
        "pathogen": "Fungus (Pseudocercospora vitis)",
        "action": "Apply a copper-based fungicide, mancozeb, or captan when dark angular spots appear on mature leaves.",
        "prevention": "Ensure good air circulation, drip irrigation instead of overhead sprays, and autumn leaf sanitation.",
    },
    "Grape___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Maintain canopy management and routine vineyard scouting.",
        "prevention": "Keep soil well-drained and sanitize pruning equipment between vines.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "severity": "Critical",
        "pathogen": "Bacterium (Candidatus Liberibacter asiaticus)",
        "action": "No cure is available. Immediately isolate/report suspected trees, control Asian citrus psyllid vectors, and remove severely infected trees to protect the grove.",
        "prevention": "Plant only certified disease-free nursery stock and maintain aggressive psyllid monitoring and control.",
    },
    "Peach___Bacterial_spot": {
        "severity": "Moderate–High",
        "pathogen": "Bacterium (Xanthomonas arboricola pv. pruni)",
        "action": "Apply fixed copper sprays at dormant/bud-swell or oxytetracycline where permitted during active shoot growth.",
        "prevention": "Choose resistant cultivars, avoid sandy wind-exposed sites without windbreaks, and avoid high nitrogen.",
    },
    "Peach___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue balanced irrigation and seasonal orchard care.",
        "prevention": "Scout regularly for shot-hole lesions, brown rot, or leaf curl during cool, wet springs.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "severity": "High",
        "pathogen": "Bacterium (Xanthomonas campestris pv. vesicatoria)",
        "action": "Apply copper hydroxide plus mancozeb as a preventive spray; remove and destroy heavily spotted plants.",
        "prevention": "Use certified disease-free seed, rotate away from solanaceous crops for 2–3 years, and avoid overhead watering.",
    },
    "Pepper,_bell___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Maintain consistent soil moisture and balanced nutrients.",
        "prevention": "Mulch soil to prevent splash dispersal and space plants for proper airflow.",
    },
    "Potato___Early_blight": {
        "severity": "Moderate–High",
        "pathogen": "Fungus (Alternaria solani)",
        "action": "Apply chlorothalonil, mancozeb, or azoxystrobin fungicide on a 7–10 day schedule once concentric target lesions appear.",
        "prevention": "Rotate crops every 3 years, remove volunteer potatoes, and avoid overhead irrigation late in the day.",
    },
    "Potato___Late_blight": {
        "severity": "Critical",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "action": "Act immediately: remove/bag infected foliage and apply protective/translaminar fungicides (mancozeb, chlorothalonil, or cymoxanil-based products).",
        "prevention": "Plant certified blight-free seed tubers, hill soil well to protect tubers, and destroy cull piles.",
    },
    "Potato___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Keep hilling soil and monitor lower leaves during cool, wet weather.",
        "prevention": "Maintain airflow between rows and inspect regularly for early or late blight symptoms.",
    },
    "Raspberry___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue regular watering, mulching, and cane pruning.",
        "prevention": "Prune out spent fruited canes after harvest to reduce fungal humidity inside the patch.",
    },
    "Soybean___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue periodic field scouting during reproductive stages.",
        "prevention": "Practice crop rotation and maintain weed control to maximize airflow and yield.",
    },
    "Squash___Powdery_mildew": {
        "severity": "Moderate",
        "pathogen": "Fungus (Podosphaera xanthii / Erysiphe cichoracearum)",
        "action": "Spray neem oil, potassium bicarbonate, wettable sulfur, or chlorothalonil at the earliest white spots on upper/lower leaf surfaces.",
        "prevention": "Plant resistant squash cultivars, maximize spacing/sunlight, and water at the soil line.",
    },
    "Strawberry___Leaf_scorch": {
        "severity": "Moderate",
        "pathogen": "Fungus (Diplocarpon earlianum)",
        "action": "Remove heavily scorched leaves and apply captan or copper-based fungicide after harvest or during early spring growth.",
        "prevention": "Use drip irrigation, renew beds regularly, and select leaf-scorch resistant varieties.",
    },
    "Strawberry___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Maintain clean straw mulch and drip irrigation.",
        "prevention": "Avoid overcrowding runners and inspect regularly for fungal spotting.",
    },
    "Tomato___Bacterial_spot": {
        "severity": "High",
        "pathogen": "Bacterium (Xanthomonas spp.)",
        "action": "Remove heavily infected leaves; apply fixed copper + mancozeb sprays early and avoid working in wet foliage.",
        "prevention": "Use pathogen-free seed/transplants, drip irrigation, and a 3-year crop rotation away from tomatoes/peppers.",
    },
    "Tomato___Early_blight": {
        "severity": "Moderate–High",
        "pathogen": "Fungus (Alternaria solani)",
        "action": "Prune affected lower leaves and apply chlorothalonil, mancozeb, or copper fungicide every 7–10 days.",
        "prevention": "Stake/cage tomatoes off the soil, mulch heavily to stop rain splash, and rotate crops annually.",
    },
    "Tomato___Late_blight": {
        "severity": "Critical",
        "pathogen": "Oomycete (Phytophthora infestans)",
        "action": "Remove and bag infected plant material immediately; apply preventive fungicide (chlorothalonil, mancozeb, or copper) to protect healthy plants.",
        "prevention": "Avoid wet foliage overnight, space plants generously, and choose late-blight resistant varieties.",
    },
    "Tomato___Leaf_Mold": {
        "severity": "Moderate",
        "pathogen": "Fungus (Passalora fulva)",
        "action": "Increase ventilation (especially in greenhouses), remove lower infected leaves, and apply chlorothalonil or copper fungicide.",
        "prevention": "Keep relative humidity below 85%, water at the root zone, and plant resistant tomato hybrids.",
    },
    "Tomato___Septoria_leaf_spot": {
        "severity": "Moderate–High",
        "pathogen": "Fungus (Septoria lycopersici)",
        "action": "Remove lower spotted leaves, mulch soil, and apply chlorothalonil, mancozeb, or copper fungicide weekly during wet weather.",
        "prevention": "Sanitize stakes/cages, destroy infected plant debris (do not compost), and rotate crops.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "severity": "Moderate",
        "pathogen": "Pest (Tetranychus urticae)",
        "action": "Rinse leaf undersides with a strong water spray; apply insecticidal soap, neem oil, or a targeted miticide (abamectin/spinosad) if severe.",
        "prevention": "Reduce dust and drought stress, encourage predatory mites, and avoid broad-spectrum insecticides.",
    },
    "Tomato___Target_Spot": {
        "severity": "Moderate",
        "pathogen": "Fungus (Corynespora cassiicola)",
        "action": "Apply azoxystrobin, chlorothalonil, or mancozeb fungicide and remove severely lesioned lower foliage.",
        "prevention": "Improve airflow by staking/pruning suckers, water at the base, and rotate away from solanaceous crops.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "severity": "Critical",
        "pathogen": "Virus (TYLCV — transmitted by whiteflies)",
        "action": "No chemical cure exists. Uproot and bag infected plants immediately and control whiteflies with sticky traps, insecticidal soap, or neem oil.",
        "prevention": "Use insect-proof netting for seedlings, reflective mulch, and TYLCV-resistant tomato hybrids.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "severity": "High",
        "pathogen": "Virus (ToMV)",
        "action": "Remove and destroy infected plants; wash hands and disinfect tools (10% bleach or milk solution) to stop mechanical spread.",
        "prevention": "Plant resistant cultivars, avoid tobacco products near plants, and buy certified virus-free seeds.",
    },
    "Tomato___healthy": {
        "severity": "None",
        "pathogen": "None detected",
        "action": "No treatment required. Continue consistent soil-level watering, staking, and routine leaf inspection.",
        "prevention": "Mulch around stems, maintain balanced nutrition, and monitor lower leaves weekly.",
    },
}


def get_recommendation(raw_label: str) -> dict[str, str]:
    """Return structured agronomic recommendation for a predicted class label."""
    return RECOMMENDATIONS.get(
        raw_label,
        {
            "severity": "Unknown",
            "pathogen": "Consult local agricultural extension",
            "action": "Isolate the affected plant and verify symptoms with an agronomist before chemical treatment.",
            "prevention": "Maintain good airflow, sanitation, and crop rotation.",
        },
    )
