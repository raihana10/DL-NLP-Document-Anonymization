"""API FastAPI et interface web de Discreta."""
from contextlib import asynccontextmanager
from pathlib import Path
import re

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from discreta.inference import Predictor, load_predictor
from discreta.masquage import resoudre_chevauchements
from discreta.regles import detecter_regles
from discreta.tokenizer import extraire_entites_bio, tokeniser_avec_positions

LONGUEUR_MAX = 20_000
_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"
_DECOUPAGE_PHRASE = re.compile(r"[^\n.!?]+(?:[.!?]+|\n+|$)")

_predictor: Predictor | None = None


def _obtenir_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = load_predictor()
    return _predictor


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _obtenir_predictor()
    yield


app = FastAPI(
    title="Discreta",
    description="Détection et masquage assisté des informations personnelles (FR/EN).",
    lifespan=_lifespan,
)
app.mount("/static", StaticFiles(directory=_INDEX_HTML.parent), name="static")


class RequeteTexte(BaseModel):
    texte: str


def _valider_texte(texte: str) -> None:
    if not texte or not texte.strip():
        raise HTTPException(status_code=422, detail="Le texte est vide.")
    if len(texte) > LONGUEUR_MAX:
        raise HTTPException(
            status_code=413,
            detail=f"Texte trop long : {len(texte)} caractères, maximum {LONGUEUR_MAX}.",
        )


def _detecter_entites(texte: str) -> list[dict]:
    predictor = _obtenir_predictor()

    segments = []
    for m in _DECOUPAGE_PHRASE.finditer(texte):
        seg_texte = m.group(0)
        seg_tokens = tokeniser_avec_positions(seg_texte, normaliser=True)
        if not seg_tokens:
            continue
        decalage = m.start()
        tokens_absolus = [
            type(t)(texte=t.texte, debut=t.debut + decalage, fin=t.fin + decalage)
            for t in seg_tokens
        ]
        segments.append((tokens_absolus, [t.texte for t in tokens_absolus]))

    entites_modele: list[dict] = []
    if segments:
        tags_par_segment = predictor.predict_batch([toks for _, toks in segments])
        for (tokens_absolus, _), tags in zip(segments, tags_par_segment):
            entites_modele.extend(
                extraire_entites_bio(texte, tokens_absolus, tags, source="modele", reparer=True)
            )

    entites_regles = detecter_regles(texte)
    return resoudre_chevauchements(entites_modele + entites_regles)


@app.get("/")
def accueil():
    if not _INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Interface web introuvable.")
    return FileResponse(_INDEX_HTML)


@app.get("/health")
def sante():
    _obtenir_predictor()
    return {"status": "ok"}


@app.post("/api/detecter")
def detecter(requete: RequeteTexte):
    _valider_texte(requete.texte)
    return {"entites": _detecter_entites(requete.texte)}


@app.post("/api/detecter-fichier")
async def detecter_fichier(fichier: UploadFile = File(...)):
    nom = (fichier.filename or "").lower()
    if nom and not nom.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Seuls les fichiers .txt sont acceptés.")

    contenu_brut = await fichier.read()
    try:
        texte = contenu_brut.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Fichier illisible : encodage UTF-8 attendu.",
        ) from exc

    _valider_texte(texte)
    return {"entites": _detecter_entites(texte)}
