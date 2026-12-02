#!/usr/bin/env python3
"""Public-Domain & Open-Access Historical Physics & Mathematics OCR Dataset Builder.

Builds a 3-pillar, strictly public-domain / open-access multimodal OCR dataset:
  1. real_scans/: Public-domain (pre-1925 and verified EU life+70 PD classics
     such as Sommerfeld, Weber, Hilbert, Planck, Weyl) plus CC-BY/PD-mark/OA
     physics & math scans harvested politely via official documented APIs
     (Internet Archive IIIF, GDZ Goettingen IIIF, e-rara.ch ETH Zurich IIIF,
     NUMDAM open-access OAI-PMH). Every row logs exact license & provenance.
  2. vintage_latex/: 100% exact LaTeX/Markdown ground-truth textbook & journal
     pages spanning both pre-1925 Antiqua/Fraktur and classic 1930s-1980s
     Springer/Teubner/Dover theoretical-physics typesetting, compiled with
     pdflatex/xelatex + pdftoppm and degraded with a deterministic Vintage Book
     pipeline. Splits strictly disjoint train.jsonl and eval.jsonl.
  3. hist_fraktur/: Historical German print / Fraktur / handwriting samples
     fetched from public Hugging Face Datasets Server endpoints and optional
     Zenodo GT4HistOCR metadata fallback (graceful skip on timeout/oversize).
  4. preview_samples.png: Clean 2x2 contact sheet (2 real scans + 2 vintage
     LaTeX pages) with zero PNG metadata chunks.

Zero anti-bot/CAPTCHA circumvention, zero em/en-dashes, zero PII, strict finite
JSON/JSONL (allow_nan=False).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Pillow (PIL) is required to run build_hist_math_phys_ocr_dataset.py") from exc


USER_AGENT = "rooflab-hist-ocr-builder/1.0 (+https://github.com/scientist42-lab/rooflab)"
DEFAULT_OUT_DIR = os.environ.get("ORION_HIST_OCR_OUT", "./datasets/hist_math_phys_ocr")

_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_YEAR_US_PUBLIC_DOMAIN = 1924

# Authors whose German/European classic monographs & lectures are public domain under EU life+70
# (author death <= 1955; verified alongside publication year <= 1965 or explicit PD/CC rights).
_EU_PD_CLASSIC_AUTHORS: dict[str, int] = {
    "sommerfeld": 1951,
    "weber": 1913,
    "hilbert": 1943,
    "planck": 1947,
    "weyl": 1955,
    "riemann": 1866,
    "helmholtz": 1894,
    "boltzmann": 1906,
    "maxwell": 1879,
    "rayleigh": 1919,
    "poincare": 1912,
    "minkowski": 1909,
    "lorentz": 1928,
}

_US_GOV_PD_TOKENS: tuple[str, ...] = (
    "nasa",
    "naca",
    "national advisory committee for aeronautics",
    "national aeronautics and space administration",
    "national bureau of standards",
    "abramowitz",
    "stegun",
    "u.s. government",
    "united states atomic energy commission",
)

# Curated historical physics, math & engineering Internet Archive items
# (pre-1925 PD + US-Gov NACA/NASA/NBS PD + verified PD/EU life+70 classics).
# License, rights, creator, and year are re-verified at runtime from archive.org/metadata/<id>.
CURATED_IA_ITEMS: tuple[dict[str, str], ...] = (
    {"id": "handbookofmathem00abra", "hint": "Abramowitz Stegun Handbook of Mathematical Functions NBS 1964"},
    {"id": "diemaschinenele00bachgoog", "hint": "Bach Die Maschinenelemente"},
    {"id": "huettedesingenie01akaduoft", "hint": "Huette des Ingenieurs Taschenbuch Band 1"},
    {"id": "atombauundspekt01sommgoog", "hint": "Sommerfeld Atombau und Spektrallinien"},
    {"id": "zeitschriftdesve01vere", "hint": "Zeitschrift des Vereines deutscher Ingenieure VDI"},
    {"id": "dinglerspolytech1865ding", "hint": "Dinglers Polytechnisches Journal"},
    {"id": "electricandmagne02maxwrich", "hint": "Maxwell Electricity and Magnetism Vol 2"},
    {"id": "hydrodynamics00lambgoog", "hint": "Lamb Hydrodynamics"},
    {"id": "gruppentheorieun00weyl", "hint": "Weyl Gruppentheorie und Quantenmechanik"},
    {"id": "grundlagendergeo00hilbuoft", "hint": "Hilbert Grundlagen der Geometrie"},
    {"id": "vorlesungenber00plan", "hint": "Planck Vorlesungen ueber Thermodynamik"},
    {"id": "diepartiellen01webeuoft", "hint": "Weber Die partiellen Differential-Gleichungen"},
    {"id": "appliedelasticit00timouoft", "hint": "Timoshenko Applied Elasticity"},
    {"id": "gesammeltemathem00riemuoft", "hint": "Riemann Gesammelte mathematische Werke"},
    {"id": "dynamicaltheoryo00jeanuoft", "hint": "Jeans Dynamical Theory of Gases"},
    {"id": "methodendermathe01couruoft", "hint": "Courant Hilbert Methoden der mathematischen Physik"},
    {"id": "optics00somm", "hint": "Sommerfeld Optics Lectures on Theoretical Physics"},
    {"id": "vorlesungenberta00planuoft", "hint": "Planck Vorlesungen ueber Theorie der Waermestrahlung"},
    {"id": "raumzeitmateriev00weyluoft", "hint": "Weyl Raum Zeit Materie"},
    {"id": "treatiseonelect01maxwgoog", "hint": "Maxwell Treatise on Electricity and Magnetism Vol 1"},
    {"id": "theoryofsound01raylrich", "hint": "Rayleigh The Theory of Sound Vol 1"},
    {"id": "treatiseonanalyt00whituoft", "hint": "Whittaker Analytical Dynamics"},
    {"id": "treatiseonmathe00lovegoog", "hint": "Love Mathematical Theory of Elasticity"},
    {"id": "relativityspecia00einsuoft", "hint": "Einstein Relativity Special and General"},
    {"id": "handbookofmathem0000abra", "hint": "Abramowitz Stegun Handbook of Mathematical Functions AMS 55"},
    {"id": "elementsofthermo00stevgoog", "hint": "Elements of Thermodynamics & Steam Engineering"},
    {"id": "electricmotors00crocgoog", "hint": "Crocker Electric Motors Alternating & Direct Current"},
    {"id": "strengthofmateri00merr", "hint": "Merriman Mechanics of Materials"},
    {"id": "diemaschinenelem01bachgoog", "hint": "Bach Die Maschinenelemente Band 1"},
    {"id": "vorlesungenber01foppuoft", "hint": "Foeppl Vorlesungen ueber technische Mechanik"},
)

CURATED_GDZ_PPNS: tuple[dict[str, str], ...] = (
    {"ppn": "PPN235181684_0054", "hint": "Mathematische Annalen Bd 54 (1901)"},
    {"ppn": "PPN235181684_0077", "hint": "Mathematische Annalen Bd 77 (1916)"},
    {"ppn": "PPN252457811_1915", "hint": "Nachrichten Koenigl Gesell Wiss Goettingen (1915)"},
)

CURATED_ERARA_IDS: tuple[str, ...] = (
    "11474",
    "15219",
)

# Open-access NUMDAM mathematical journal OAI-PMH sets (scanned mid-20th-century mathematics & mechanics)
CURATED_NUMDAM_SETS: tuple[dict[str, str], ...] = (
    {"set": "AIHP", "hint": "Annales de l Institut Henri Poincare (NUMDAM OA)"},
    {"set": "BSMF", "hint": "Bulletin de la Societe Mathematique de France (NUMDAM OA)"},
)

# ETH e-periodica official OAI-PMH sets (Swiss engineering & physics journals, CC/PD open access)
CURATED_EPERIODICA_SETS: tuple[dict[str, str], ...] = (
    {"set": "sbz-002", "hint": "Schweizerische Bauzeitung ETH e-periodica"},
    {"set": "ens-001", "hint": "L Enseignement Mathematique ETH e-periodica"},
)

# NASA Technical Reports Server (NTRS) public citation search queries (US-Gov Public Domain)
CURATED_NTRS_QUERIES: tuple[str, ...] = (
    "NACA Report aerodynamics boundary layer",
    "thermodynamics nozzle heat transfer NACA",
    "NACA Report wing fuselage beam stress structure",
)

DEGRADATION_PROFILES: tuple[str, ...] = (
    "clean_archive_1920",
    "yellowed_annalen_1905",
    "bleedthrough_paperback_1912",
    "skewed_gutter_scan_1895",
    "foxed_library_microfilm_1888",
    "springer_yellowed_1965",
    "dover_paperback_1974",
    "teubner_mono_1952",
)

# Built-in historical German & English physics/math page blocks (100% public domain scientific prose)
_GERMAN_SECTIONS: tuple[dict[str, Any], ...] = (
    {
        "title": "Ueber die Grundgleichungen der Elektrodynamik ruhender Koerper",
        "section": "1",
        "prose": (
            "Es seien im freien Aether sowie in homogenen isotropen Mitteln die elektrische Feldstaerke "
            "durch den Vektor $\\mathfrak{E}$ und die magnetische Feldstaerke durch $\\mathfrak{H}$ bezeichnet. "
            "Nach den Maxwellschen Ansaetzen genuegen diese Groessen im Innern eines Leiters vom "
            "spezifischen Leitvermoegen $\\sigma$ und der Dielektrizitaetskonstante $\\varepsilon$ den "
            "Differentialgleichungen der elektrodynamischen Ausbreitung."
        ),
        "eqs": [
            r"\operatorname{rot} \mathfrak{H} = \frac{1}{c} \frac{\partial \mathfrak{D}}{\partial t} + \frac{4\pi}{c} \mathfrak{j}",
            r"\operatorname{rot} \mathfrak{E} = -\frac{1}{c} \frac{\partial \mathfrak{B}}{\partial t}",
            r"\operatorname{div} \mathfrak{D} = 4\pi \rho, \qquad \operatorname{div} \mathfrak{B} = 0",
        ],
        "theorem_kind": "Satz",
        "theorem_body": (
            "Fuer jedes geschlossene Flaechenstueck $F$, welches ein Volumen $V$ begrenzt, ergibt sich "
            "die zeitliche Aenderung der elektromagnetischen Gesamtenergie gleich dem negativen "
            "Poyntingschen Energiestrom durch $F$ vermindert um die Joulesche Waermeentwicklung."
        ),
        "proof": (
            "Multipliziert man die erste Gleichung skalar mit $\\mathfrak{E}$ und die zweite mit "
            "$\\mathfrak{H}$ und subtrahiert, so liefert die vektorielle Identitaet "
            "$\\operatorname{div}[\\mathfrak{E},\\mathfrak{H}] = \\mathfrak{H}\\operatorname{rot}\\mathfrak{E} "
            "- \\mathfrak{E}\\operatorname{rot}\\mathfrak{H}$ nach Integration ueber $V$ mittels "
            "des Gaussschen Satzes unmittelbar die behauptete Energiebilanz."
        ),
        "footnote": "Vgl. H. Hertz, Untersuchungen ueber die Ausbreitung der elektrischen Kraft, Leipzig 1892.",
    },
    {
        "title": "Zur Theorie der Waermestrahlung und des Wirkungsquantums",
        "section": "2",
        "prose": (
            "Betrachtet man ein System von $N$ linearen elektrischen Oszillatoren der Eigenfrequenz $\\nu$, "
            "welche sich innerhalb eines von spiegelnden Waenden umschlossenen Hohlraums im "
            "thermodynamischen Gleichgewicht bei der absoluten Temperatur $T$ befinden, so bestimmt "
            "sich die Entropie $S$ aus der Wahrscheinlichkeit $W$ nach dem Boltzmannschen Prinzip."
        ),
        "eqs": [
            r"S = k \ln W, \qquad U_N = N \frac{h\nu}{e^{h\nu / kT} - 1}",
            r"K_\nu = \frac{h\nu^3}{c^2} \frac{1}{e^{h\nu / kT} - 1}",
            r"\int_0^\infty K_\nu\, d\nu = \frac{2\pi^4 k^4}{15 c^2 h^3} T^4",
        ],
        "theorem_kind": "Lehrsatz",
        "theorem_body": (
            "Im Grenzfall grosser Wellenlaengen und hoher Temperaturen ($h\\nu \\ll kT$) geht das "
            "Strahlungsgesetz asymptotisch in die klassische Rayleigh-Jeanssche Formel ueber, "
            "waehrend fuer $h\\nu \\gg kT$ das Wiensche Verschiebungsgesetz erreicht wird."
        ),
        "proof": (
            "Entwickelt man die Exponentialfunktion im Nenner fuer kleine Argumente "
            "$x = h\\nu / (kT)$ bis zur linearen Ordnung $e^x - 1 \\approx x$, so kuerzt sich das "
            "Plancksche Wirkungsquantum $h$ heraus und es verbleibt $U_1 = kT$."
        ),
        "footnote": "Siehe M. Planck, Vorlesungen ueber die Theorie der Waermestrahlung, 2. Aufl., 1913.",
    },
    {
        "title": "Die Feldgleichungen der Gravitation in allgemeiner Kovarianz",
        "section": "3",
        "prose": (
            "In einer vierdimensionalen Raum-Zeit-Mannigfaltigkeit mit dem metrischen Fundamentaltensor "
            "$g_{\\mu\\nu}$ werden die Christoffelschen Dreiindizes-Symbole zweiter Art aus den ersten "
            "Ableitungen der Metrik gebildet. Verschwindet die kovariante Divergenz des "
            "Energie-Impuls-Tensors $T_{\\mu\\nu}$, so folgt die Erhaltung von Energie und Impuls."
        ),
        "eqs": [
            r"\Gamma^\lambda_{\mu\nu} = \frac{1}{2} g^{\lambda\sigma} \left(\frac{\partial g_{\mu\sigma}}{\partial x^\nu} + \frac{\partial g_{\nu\sigma}}{\partial x^\mu} - \frac{\partial g_{\mu\nu}}{\partial x^\sigma}\right)",
            r"R_{\mu\nu} - \frac{1}{2} g_{\mu\nu} R = -\kappa T_{\mu\nu}",
            r"\delta \int ds = \delta \int \sqrt{g_{\mu\nu}\, dx^\mu dx^\nu} = 0",
        ],
        "theorem_kind": "Hilfssatz",
        "theorem_body": (
            "Der verjuengte Einsteintensor $G_{\\mu\\nu} = R_{\\mu\\nu} - \\frac{1}{2} g_{\\mu\\nu} R$ "
            "besitzt identisch verschwindende kovariante Divergenz $G^{\\mu\\nu}_{\\ ;\\nu} = 0$."
        ),
        "proof": (
            "Durch zweimalige Verjuengung der zweiten Bianchischen Identitaet fuer den "
            "Riemannschen Kruemmungstensor $R^\\rho_{\\ \\sigma\\mu\\nu}$ erhaelt man sofort "
            "$R^\\nu_{\\ \\mu;\\nu} = \\frac{1}{2} \\partial_\\mu R$, woraus die Behauptung folgt."
        ),
        "footnote": "Vgl. A. Einstein, Annalen der Physik, Band 49, S. 769-822, 1916.",
    },
    {
        "title": "Ueber die Quantelung bedingt periodischer mechanischer Systeme",
        "section": "4",
        "prose": (
            "Besitzt ein mechanisches System von $f$ Freiheitsgraden mit den verallgemeinerten "
            "Koordinaten $q_k$ und kanonisch konjugierten Impulsen $p_k$ eine vollstaendig "
            "separierbare Hamilton-Jacobi-Differentialgleichung, so bestimmen sich die erlaubten "
            "stationaeren Bahnen durch Phasenintegrale ueber volle Umlaeufe."
        ),
        "eqs": [
            r"J_k = \oint p_k\, dq_k = n_k h \qquad (n_k = 0, 1, 2, \dots)",
            r"E_{n, k} = -\frac{R h c Z^2}{(n + k)^2} \left[1 + \frac{\alpha^2 Z^2}{n+k}\left(\frac{1}{k} - \frac{3}{4(n+k)}\right)\right]",
        ],
        "theorem_kind": "Satz",
        "theorem_body": (
            "Die Feinstrukturkonstante $\\alpha = \\frac{e^2}{\\hbar c}$ bestimmt die relative "
            "Aufspaltung der Spektrallinien wasserstoffaehnlicher Atome infolge der relativistischen "
            "Massenveraenderlichkeit des Elektrons."
        ),
        "proof": (
            "Setzt man die relativistische Energie-Impuls-Beziehung in die radiale "
            "Hamilton-Jacobi-Gleichung ein und wertet das komplexe Umlaufintegral durch "
            "Residuenrechnung aus, so entsteht der angegebene Korrekturterm zweiter Ordnung."
        ),
        "footnote": "Vgl. A. Sommerfeld, Atombau und Spektrallinien, Braunschweig 1919.",
    },
    {
        "title": "Ueber die Kruemmung der Flaechen und das Theorema Egregium",
        "section": "5",
        "prose": (
            "Auf einer zweimal stetig differenzierbaren Flaeche im dreidimensionalen Raume seien "
            "durch die erste Fundamentalform $ds^2 = E\\,du^2 + 2F\\,du\\,dv + G\\,dv^2$ die "
            "inneren Laengen- und Winkelmessungen vollstaendig festgelegt. Das Gausssche "
            "Kruemmungsmass $K$ laesst sich allein durch $E, F, G$ und deren Ableitungen ausdruecken."
        ),
        "eqs": [
            r"K = \frac{LN - M^2}{EG - F^2}, \qquad ds^2 = E\,du^2 + 2F\,du\,dv + G\,dv^2",
            r"\iint_{\Delta} K\, dA = \alpha + \beta + \gamma - \pi",
        ],
        "theorem_kind": "Satz",
        "theorem_body": (
            "Bei jeder laengentreuen Verbiegung einer Flaeche bleibt das Gausssche Kruemmungsmass "
            "$K$ in einander entsprechenden Punkten ungeaendert erhalten."
        ),
        "proof": (
            "Drueckt man den Brioschischen Ausdruck fuer $K$ mittels der Christoffelschen "
            "Groessen erster Art aus, so verschwinden alle Koeffizienten der zweiten Fundamentalform."
        ),
        "footnote": "Siehe C. F. Gauss, Disquisitiones generales circa superficies curvas, Goettingen 1827.",
    },
)

_ENGLISH_SECTIONS: tuple[dict[str, Any], ...] = (
    {
        "title": "On the Irrotational Motion of an Incompressible Fluid",
        "section": "1",
        "prose": (
            "Let the velocity potential $\\phi(x, y, z, t)$ satisfy Laplaces equation throughout a "
            "simply connected region occupied by an incompressible frictionless liquid of uniform "
            "density $\\rho$. When external forces derive from a single-valued potential $\\Omega$, "
            "the Eulerian equations of motion admit Bernoullis first integral."
        ),
        "eqs": [
            r"\nabla^2 \phi = \frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial y^2} + \frac{\partial^2 \phi}{\partial z^2} = 0",
            r"\frac{p}{\rho} + \frac{1}{2} \left|\nabla \phi\right|^2 + \Omega - \frac{\partial \phi}{\partial t} = F(t)",
            r"\frac{D \boldsymbol{\omega}}{D t} = (\boldsymbol{\omega} \cdot \nabla) \mathbf{u}",
        ],
        "theorem_kind": "Theorem",
        "theorem_body": (
            "The circulation $\\Gamma = \\oint_C \\mathbf{u} \\cdot d\\mathbf{s}$ around any closed "
            "material circuit moving with a barotropic inviscid fluid remains invariant in time."
        ),
        "proof": (
            "Differentiating along the fluid path yields $\\frac{D\\Gamma}{Dt} = "
            "\\oint_C \\left(\\frac{D\\mathbf{u}}{Dt} \\cdot d\\mathbf{s} + \\mathbf{u} \\cdot d\\mathbf{u}\\right) "
            "= -\\oint_C d\\left(\\int \\frac{dp}{\\rho} + \\Omega - \\frac{1}{2} q^2\\right) = 0$."
        ),
        "footnote": "See H. Lamb, Hydrodynamics, 4th ed., Cambridge University Press, 1916.",
    },
    {
        "title": "Vibrations of Continuous Elastic Membranes and Plates",
        "section": "2",
        "prose": (
            "Suppose a uniform flexible membrane of superficial density $\\rho_0$ is stretched with "
            "constant tension $T_1$ across a closed plane boundary $\\partial D$. Small transverse "
            "displacements $w(x, y, t)$ obey the two-dimensional wave equation subject to homogeneous "
            "Dirichlet conditions on the clamped perimeter."
        ),
        "eqs": [
            r"\frac{\partial^2 w}{\partial t^2} = c^2 \left(\frac{\partial^2 w}{\partial x^2} + \frac{\partial^2 w}{\partial y^2}\right), \qquad c^2 = \frac{T_1}{\rho_0}",
            r"w_{mn}(r, \theta, t) = A_{mn} J_m\!\left(\frac{\xi_{mn} r}{a}\right) \cos(m\theta + \epsilon_m) \cos(\omega_{mn} t)",
        ],
        "theorem_kind": "Proposition",
        "theorem_body": (
            "Eigenfunctions $u_j$ and $u_k$ corresponding to distinct characteristic frequencies "
            "$\\omega_j \\neq \\omega_k$ are strictly orthogonal over the domain $D$."
        ),
        "proof": (
            "Applying Greens second identity to $u_j \\nabla^2 u_k - u_k \\nabla^2 u_j$ over $D$ "
            "with vanishing boundary trace gives $(\\lambda_j - \\lambda_k) \\iint_D u_j u_k\\, dA = 0$."
        ),
        "footnote": "Compare Lord Rayleigh, The Theory of Sound, Vol. I, Macmillan, London, 1894.",
    },
    {
        "title": "On the Representation of Analytic Functions and Series",
        "section": "3",
        "prose": (
            "Consider a function $f(z)$ holomorphic inside and upon a simple closed rectifiable contour "
            "$C$ in the complex plane. By Cauchys integral theorem, the value at any interior point "
            "$z_0$ as well as all derivatives of arbitrary order $n$ follow by contour integration."
        ),
        "eqs": [
            r"f^{(n)}(z_0) = \frac{n!}{2\pi i} \oint_C \frac{f(\zeta)}{(\zeta - z_0)^{n+1}}\, d\zeta",
            r"\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s} = \prod_{p} \left(1 - p^{-s}\right)^{-1} \qquad (\operatorname{Re} s > 1)",
        ],
        "theorem_kind": "Theorem",
        "theorem_body": (
            "If $f(z)$ is bounded and holomorphic throughout the entire finite complex plane, then "
            "$f(z)$ reduces identically to a constant."
        ),
        "proof": (
            "Taking $C$ as a circle of radius $R$ centered at $z_0$ with $|f(\\zeta)| \\le M$ gives "
            "$|f'(z_0)| \\le M / R$. Letting $R \\to \\infty$ forces $f'(z_0) = 0$ everywhere."
        ),
        "footnote": "Cf. B. Riemann, Gesammelte mathematische Werke, Teubner, Leipzig, 1892.",
    },
    {
        "title": "Hamiltonian Canonical Equations and Poisson Brackets",
        "section": "4",
        "prose": (
            "In analytical dynamics, the passage from Lagrangian generalized velocities $\\dot{q}_r$ "
            "to canonical momenta $p_r = \\partial L / \\partial \\dot{q}_r$ transforms the equations "
            "of motion into a symmetric first-order system governed by the Hamiltonian $H(q, p, t)$."
        ),
        "eqs": [
            r"\dot{q}_r = \frac{\partial H}{\partial p_r}, \qquad \dot{p}_r = -\frac{\partial H}{\partial q_r}",
            r"\{u, v\} = \sum_{r=1}^{n} \left(\frac{\partial u}{\partial q_r}\frac{\partial v}{\partial p_r} - \frac{\partial u}{\partial p_r}\frac{\partial v}{\partial q_r}\right)",
            r"\frac{du}{dt} = \frac{\partial u}{\partial t} + \{u, H\}",
        ],
        "theorem_kind": "Lemma",
        "theorem_body": (
            "A transformation $(q, p) \\mapsto (Q, P)$ preserves Hamiltons equations for every "
            "Hamiltonian if and only if the fundamental Poisson brackets remain invariant."
        ),
        "proof": (
            "Expressing the differential $p_r\\,dq_r - P_r\\,dQ_r = dS$ as an exact differential of a "
            "generating function $S$ establishes symplectic preservation of phase-space volume."
        ),
        "footnote": "See E. T. Whittaker, Analytical Dynamics, 2nd ed., Cambridge, 1917.",
    },
    {
        "title": "The Second Law of Thermodynamics and Carnot Cycles",
        "section": "5",
        "prose": (
            "Consider a reversible cyclic engine operating between two thermal reservoirs maintained "
            "at absolute temperatures $T_1 > T_2$. By integrating the reduced heat increments around "
            "any reversible closed path in the state plane, Clausius established the existence of entropy."
        ),
        "eqs": [
            r"\oint_{\text{rev}} \frac{\delta Q}{T} = 0, \qquad dS = \frac{\delta Q_{\text{rev}}}{T}",
            r"dF = -S\,dT - p\,dV, \qquad \left(\frac{\partial S}{\partial V}\right)_T = \left(\frac{\partial p}{\partial T}\right)_V",
        ],
        "theorem_kind": "Theorem",
        "theorem_body": (
            "No cyclic heat engine operating exclusively between two fixed temperatures can exceed "
            "the thermal efficiency $\\eta_C = 1 - T_2 / T_1$ of a reversible Carnot cycle."
        ),
        "proof": (
            "Coupling a hypothetical super-efficient engine directly to a reversed Carnot cycle yields "
            "a net transfer of heat from the colder to the hotter body without work, contradicting Clausius."
        ),
        "footnote": "Compare J. H. Jeans, The Dynamical Theory of Gases, Cambridge, 1921.",
    },
)

# Classic 1930s-1980s Springer / Teubner / Dover theoretical-physics typesetting
# (bold upright vectors, Fraktur field vectors, Dirac bra-ket, gamma matrices, covariant tensors)
_THEORETICAL_SECTIONS_DE: tuple[dict[str, Any], ...] = (
    {
        "title": "Quantenmechanische Störungstheorie und Gruppentheoretische Entartung",
        "section": "7",
        "prose": (
            "Es sei ein ungestoerter Hamilton-Operator $\\hat{H}_0$ mit diskretem Eigenwertspektrum "
            "$E_n^{(0)}$ vorgegeben. Unter einer kleinen zeitunabhaengigen Stoerung $\\lambda \\hat{V}$ "
            "verschieben sich die Energieeigenwerte gemaess der Rayleigh-Schroedinger-Entwicklung in Matrixelementen "
            "der Eigenzustaende $|n^{(0)}\\rangle$."
        ),
        "eqs": [
            r"\langle m^{(0)} | \hat{H}_0 + \lambda \hat{V} | n \rangle = E_n \langle m^{(0)} | n \rangle",
            r"E_n = E_n^{(0)} + \lambda \langle n^{(0)} | \hat{V} | n^{(0)} \rangle + \lambda^2 \sum_{k \neq n} \frac{|\langle k^{(0)} | \hat{V} | n^{(0)} \rangle|^2}{E_n^{(0)} - E_k^{(0)}} + \mathcal{O}(\lambda^3)",
            r"\begin{aligned} [\hat{J}_i, \hat{J}_j] &= i\hbar \varepsilon_{ijk} \hat{J}_k \\ \hat{\mathbf{J}}^2 |j, m\rangle &= \hbar^2 j(j+1) |j, m\rangle \end{aligned}",
        ],
        "theorem_kind": "Satz",
        "theorem_body": (
            "Bleibt $\\hat{H}$ invariant unter einer kompakten Lie-Gruppe $G$, so bilden die zu einem "
            "Eigenwert $E_n$ gehoerigen Eigenfunktionen einen Darstellungsraum irreduzibler Multipletts."
        ),
        "proof": (
            "Nach dem Schurschen Lemma vertauscht jeder invariante Operator auf einem irreduziblen Unterraum "
            "mit saemtlichen Gruppentransformationen und wirkt dort als Vielfaches der Identitaet."
        ),
        "footnote": "Vgl. H. Weyl, Gruppentheorie und Quantenmechanik, 2. Aufl., Hirzel, Leipzig, 1931.",
    },
    {
        "title": "Elektrodynamik bewegter Koerper und Vierertensoren der Relativitaetstheorie",
        "section": "8",
        "prose": (
            "Fasst man die elektrische Feldstaerke $\\mathbf{E}$ (bzw. in Frakturschrift $\\mathfrak{E}$) "
            "und die magnetische Induktion $\\mathbf{B}$ zum schiefsymmetrischen Feldstaerketensor "
            "$F_{\\mu\\nu} = \\partial_\\mu A_\\nu - \\partial_\\nu A_\\mu$ im vierdimensionalen Minkowski-Raum "
            "zusammen, so nehmen die inhomogenen und homogenen Maxwellschen Gleichungen kovariante Gestalt an."
        ),
        "eqs": [
            r"\partial_\mu F^{\mu\nu} = \frac{4\pi}{c} j^\nu, \qquad \partial_\lambda F_{\mu\nu} + \partial_\mu F_{\nu\lambda} + \partial_\nu F_{\lambda\mu} = 0",
            r"T^{\mu\nu} = \frac{1}{4\pi} \left( F^{\mu\alpha} F_\alpha^{\;\nu} + \frac{1}{4} g^{\mu\nu} F_{\alpha\beta} F^{\alpha\beta} \right)",
            r"\begin{aligned} \operatorname{rot} \mathfrak{E} + \frac{1}{c} \frac{\partial \mathfrak{B}}{\partial t} &= 0 \\ \operatorname{div} \mathfrak{D} &= 4\pi \rho \end{aligned}",
        ],
        "theorem_kind": "Lehrsatz",
        "theorem_body": (
            "Bei quellenfreiem Strahlungsfeld verschwindet die Spur des elektromagnetischen Energie-Impuls-Tensors "
            "$T^\\mu_{\\;\\mu} = 0$ exakt in vier Raumzeitdimensionen."
        ),
        "proof": (
            "Kontraktion des Ausdrucks $F^{\\mu\\alpha} F_{\\alpha\\mu} + g^\\mu_{\\;\\mu} F_{\\alpha\\beta} F^{\\alpha\\beta} / 4$ "
            "liefert wegen $g^\\mu_{\\;\\mu} = 4$ und Antisymmetrie identisch null."
        ),
        "footnote": "Siehe A. Sommerfeld, Vorlesungen ueber theoretische Physik, Bd. III: Elektrodynamik, 1948.",
    },
)

_THEORETICAL_SECTIONS_EN: tuple[dict[str, Any], ...] = (
    {
        "title": "Dirac Formalism, Green Functions, and Scattering Amplitudes",
        "section": "7",
        "prose": (
            "In relativistic quantum mechanics, the four-component bispinor field $\\psi(x)$ satisfies "
            "the covariant Dirac wave equation constructed from Clifford matrices $\\gamma^\\mu$ obeying "
            "the anticommutation algebra $\\{\\gamma^\\mu, \\gamma^\\nu\\} = 2 g^{\\mu\\nu} I_4$. "
            "Transition amplitudes follow from Dyson perturbation series and causal Feynman propagators."
        ),
        "eqs": [
            r"(i \hbar \gamma^\mu \partial_\mu - m c) \psi(x) = \frac{e}{c} \gamma^\mu A_\mu(x) \psi(x)",
            r"S_F(x - y) = \int \frac{d^4 p}{(2\pi)^4}\, e^{-i p \cdot (x - y)} \frac{\gamma^\mu p_\mu + m c}{p^2 - m^2 c^2 + i \epsilon}",
            r"\begin{aligned} \langle f | \hat{S} | i \rangle &= \delta_{fi} - 2\pi i\, \delta^{(4)}(P_f - P_i)\, \mathcal{M}_{fi} \\ \frac{d\sigma}{d\Omega} &= \frac{1}{64\pi^2 s} \frac{|\mathbf{p}_f|}{|\mathbf{p}_i|} |\mathcal{M}_{fi}|^2 \end{aligned}",
        ],
        "theorem_kind": "Theorem",
        "theorem_body": (
            "For any normal-ordered bilinear covariant $\\bar{\\psi} \\gamma^\\mu \\psi$, conservation of the "
            "four-current $\\partial_\\mu j^\\mu = 0$ follows directly from global $U(1)$ gauge invariance."
        ),
        "proof": (
            "Varying the Dirac Lagrangian density $\\mathcal{L} = \\bar{\\psi}(i\\gamma^\\mu \\partial_\\mu - m)\\psi$ "
            "under infinitesimal phase rotations $\\psi \\mapsto e^{-i\\alpha}\\psi$ yields Noethers conserved current."
        ),
        "footnote": "Compare P. A. M. Dirac, Principles of Quantum Mechanics, 4th ed., Oxford / Springer, 1958.",
    },
    {
        "title": "Variational Principles, Statistical Mechanics, and Functional Integrals",
        "section": "8",
        "prose": (
            "Let $\\hat{\\rho} = Z^{-1} \\exp(-\\beta \\hat{H})$ denote the canonical density operator of an "
            "interacting many-body Hamiltonian at inverse temperature $\\beta = (k_B T)^{-1}$. "
            "Expectation values of observables $\\hat{O}$ reduce to traces over complete orthonormal bases "
            "$\\{|\\phi_n\\rangle\\}$ and Euclidean path integrals in imaginary time $\\tau = it$."
        ),
        "eqs": [
            r"\langle \hat{O} \rangle_\beta = \operatorname{Tr}(\hat{\rho}\, \hat{O}) = \frac{1}{Z(\beta)} \sum_n \langle \phi_n | e^{-\beta \hat{H}} \hat{O} | \phi_n \rangle",
            r"Z(\beta) = \int_{\mathbf{x}(\beta)=\mathbf{x}(0)} \mathcal{D}\mathbf{x}(\tau)\, \exp\!\left( -\frac{1}{\hbar} \int_0^{\hbar\beta} \left[ \frac{m}{2} \dot{\mathbf{x}}^2 + V(\mathbf{x}(\tau)) \right] d\tau \right)",
            r"\begin{aligned} \delta S[A, \phi] &= \int d^4 x \left( \frac{\partial \mathcal{L}}{\partial \phi} - \partial_\mu \frac{\partial \mathcal{L}}{\partial (\partial_\mu \phi)} \right) \delta\phi = 0 \\ G^{(2)}(t_2, t_1) &= -i \langle \Omega | T\{\hat{\phi}(t_2) \hat{\phi}(t_1)\} | \Omega \rangle \end{aligned}",
        ],
        "theorem_kind": "Proposition",
        "theorem_body": (
            "The Matsubara thermal Green function is periodic (anti-periodic) in imaginary time $\\tau$ "
            "with period $\\hbar\\beta$ for bosonic (fermionic) field operators."
        ),
        "proof": (
            "Using cyclicity of the matrix trace together with Heisenberg evolution $\\hat{\\phi}(\\tau) = "
            "e^{\\tau \\hat{H}/\\hbar} \\hat{\\phi}(0) e^{-\\tau \\hat{H}/\\hbar}$ establishes the KMS boundary relation."
        ),
        "footnote": "See R. P. Feynman & A. R. Hibbs, Quantum Mechanics and Path Integrals, McGraw-Hill / Dover, 1965.",
    },
)

# Classic German & English Engineering Handbook sections (Dubbel / Bronstein / Huette / Tietze-Schenk style)
_ENGINEERING_SECTIONS_DE: tuple[dict[str, Any], ...] = (
    {
        "title": "Technische Thermodynamik, Waermeuebergang und Dampfkreislauf",
        "section": "9",
        "prose": (
            "Fuer stationaere Durchstroemung eines Kontrollvolumens mit dem Massenstrom $\\dot{m}$ "
            "verknuepft der erste Hauptsatz technische Wellenleistung $\\dot{W}_t$ und Waermestrom $\\dot{Q}$ "
            "ueber die spezifische Enthalpiedifferenz $\\Delta h$. Oberhalb des kritischen Drucks "
            "$p_{\\text{krit}} = 22.06\\,\\text{MPa}$ entfaellt die Zweiphasen-Verdampfung von Wasser; "
            "Standard-Bildungsenthalpien $\\Delta H^\\circ_f$ tabelliert das Nachschlagewerk bei $298.15\\,\\text{K}$."
        ),
        "eqs": [
            r"\dot{Q} + \dot{W}_t = \dot{m} \left[ (h_2 - h_1) + \frac{c_2^2 - c_1^2}{2} + g (z_2 - z_1) \right]",
            r"s(T, p) - s_0 = c_p \ln\!\left(\frac{T}{T_0}\right) - R_s \ln\!\left(\frac{p}{p_0}\right), \qquad \Delta g^\circ = \Delta H^\circ_f - T \Delta S^\circ",
            r"\begin{aligned} \eta_{\text{th}} &= 1 - \frac{q_{\text{ab}}}{q_{\text{zu}}} = \frac{w_t}{h_3 - h_2} \\ p_{\text{krit}} v_{\text{krit}} &= Z_c R_s T_{\text{krit}} \end{aligned}",
        ],
        "theorem_kind": "Auslegungsregel",
        "theorem_body": (
            "Bei isentroper Drosselung oder Entspannung eines realen Gases bleibt die Totalenthalpie "
            "$h_{\\text{tot}} = h + c^2 / 2$ fuer adiabate Stroemungskanaele ohne Wellenarbeit erhalten."
        ),
        "proof": (
            "Setzt man $\\dot{Q} = 0$ und $\\dot{W}_t = 0$ in der stationaeren Energiebilanz fuer vernachlaessigbare "
            "geodaetische Hoehendifferenz, folgt unmittelbar $dh + c\\,dc = 0$."
        ),
        "footnote": "Vgl. Dubbel, Taschenbuch fuer den Maschinenbau, Kap. Thermodynamik, Springer; Huette Bd. I.",
    },
    {
        "title": "Regelungstechnik, Uebertragungsfunktionen und Aktive Filterschaltungen",
        "section": "10",
        "prose": (
            "Im Laplace-Bildbereich beschreibt die komplexe Uebertragungsfunktion $G(s) = Y(s) / U(s)$ "
            "das dynamische Verhalten linearer zeitinvarianter Systeme und Operationsverstaerker-Netzwerke. "
            "Fuer eine $PT_2$-Regelstrecke bzw. ein Sallen-Key-Tiefpassfilter mit Widerstand $R$ in $\\Omega$ "
            "und Kapazitaet $C$ in $\\mu\\text{F}$ bestimmen Kennkreisfrequenz $\\omega_0$ und Daempfungsgrad "
            "$D$ die Stabilitaetsreserve im geschlossenen Regelkreis."
        ),
        "eqs": [
            r"G(s) = \frac{K \omega_0^2}{s^2 + 2 D \omega_0 s + \omega_0^2}, \qquad G_{\text{PI}}(s) = K_p \left(1 + \frac{1}{T_N s}\right)",
            r"T(s) = \frac{G_0(s)}{1 + G_0(s) H(s)}, \qquad \omega_0 = \frac{1}{\sqrt{R_1 R_2 C_1 C_2}}",
            r"\begin{aligned} Z_C(j\omega) &= \frac{1}{j \omega C}, & |G(j\omega_0)| &= \frac{K}{2D} \\ \varphi(\omega_c) &= -180^\circ + \varphi_R, & \Delta\phi &= \arg G_0(j\omega_c) + \pi \end{aligned}",
        ],
        "theorem_kind": "Stabilitaetskriterium",
        "theorem_body": (
            "Nach Hurwitz besitzt ein reelles charakteristisches Polynom $a_2 s^2 + a_1 s + a_0$ "
            "genau dann ausschliesslich Pole in der offenen linken $s$-Halbebene, wenn alle Koeffizienten "
            "$a_k > 0$ sind."
        ),
        "proof": (
            "Die Wurzeln $s_{1,2} = (-a_1 \\pm \\sqrt{a_1^2 - 4 a_0 a_2}) / (2 a_2)$ besitzen genau dann "
            "negativen Realteil, wenn Produkt $a_0 / a_2 > 0$ und Summe $-a_1 / a_2 < 0$ gelten."
        ),
        "footnote": "Siehe U. Tietze & Ch. Schenk, Halbleiter-Schaltungstechnik; Bronstein, Taschenbuch der Mathematik.",
    },
    {
        "title": "Maschinenelemente: Schrauben (VDI 2230), Waelzlager (ISO 281) und Zahnraeder (DIN 3990)",
        "section": "11",
        "prose": (
            "Zur Auslegung hochbeanspruchter Verbindungen der Festigkeitsklasse $10.9$ regelt VDI 2230 "
            "Anziehdrehmoment $M_A$ und Montagevorspannkraft $F_M$. Die dynamische Tragzahl $C$ und statische "
            "Tragzahl $C_0$ bestimmen die Lebensdauer $L_{10h}$ von Waelzlagern nach ISO 281; fuer Stirnraeder "
            "mit Normalmodul $m_n$ und Zaehnezahlverhaeltnis $z_1 / z_2$ prueft DIN 3990 Zahnfuss- "
            "($\\sigma_F$) und Flankentragfaehigkeit ($\\sigma_H$) unter Dauerfestigkeit $\\sigma_W$ und Kerbwirkungszahl $\\beta_k$."
        ),
        "eqs": [
            r"M_A = F_M \left(0{,}16 P + 0{,}58 d_2 \mu_G + \frac{D_{Km}}{2} \mu_K\right), \qquad \sigma_v = \sqrt{\sigma^2 + 3\tau^2} \le \frac{\sigma_W}{\beta_k S_D}",
            r"L_{10h} = \frac{10^6}{60 n} \left(\frac{C}{P}\right)^p, \qquad w_{\max} = \frac{F l^3}{48 E I_y}, \qquad \sigma_{b,\max} = \frac{M_b}{W_y}",
            r"\begin{aligned} \varnothing 40\,\text{H7}, \quad \varnothing 25^{+0{,}021}_{-0{,}000}, &\quad M12 \times 1{,}5 - 6\text{g} \\ R_a 1{,}6, \quad R_z 6{,}3, \quad \text{ISO 2768-mK}, &\quad \boxed{\perp \mid 0{,}05 \mid \text{A}} \end{aligned}",
        ],
        "theorem_kind": "Konstruktionsrichtlinie",
        "theorem_body": (
            "Bei kombinierter Biegung und Torsion einer Antriebswelle aus 42CrMo4+QT reduziert eine "
            "gestufte Kerbe mit $\\beta_k > 1{,}6$ die Gestaltdauerfestigkeit $\\sigma_W / \\beta_k$."
        ),
        "proof": (
            "Ueberlagert man Normalspannung $\\sigma_b = M_b / W_y$ mit Schubspannung $\\tau_t = M_t / W_t$, "
            "ergibt die Gestaltenderungsenergiehypothese nach von Mises die Vergleichsspannung $\\sigma_v$."
        ),
        "footnote": "Vgl. Roloff/Matek, Maschinenelemente; Dubbel; Gross/Hauger, Technische Mechanik 2.",
        "iso_title_block": {
            "drawing_no": "ZH-2026-420-01",
            "title": "Antriebswelle / Drive Shaft",
            "material": "42CrMo4+QT (DIN EN 10027)",
            "tolerance": "ISO 2768-mK",
            "surface": "Ra 1,6 / Rz 6,3",
            "scale": "1:2",
        },
    },
)

_ENGINEERING_SECTIONS_EN: tuple[dict[str, Any], ...] = (
    {
        "title": "Euler-Bernoulli Beam Bending, Shear Flow, and Buckling Stability",
        "section": "9",
        "prose": (
            "For a slender prismatic structural member with Youngs modulus $E$ (in $\\text{N}/\\text{mm}^2$) "
            "and second moment of area $I_y$ subjected to distributed transverse load $q(x)$, the small-deflection "
            "elastic curve $w(x)$ relates bending moment $M_b(x)$ and section modulus $W_y$. Center-loaded "
            "simply supported deflection $w_{\\max} = F l^3 / (48 E I_y)$ and von Mises equivalent stress $\\sigma_v$ "
            "govern structural fatigue design under endurance limit $\\sigma_W$ and notch factor $\\beta_k$."
        ),
        "eqs": [
            r"E I_y \frac{d^4 w}{dx^4} = q(x), \qquad M_b(x) = -E I_y w''(x), \qquad w_{\max} = \frac{F l^3}{48 E I_y}",
            r"\sigma_v = \sqrt{\sigma^2 + 3\tau^2}, \qquad L_{10h} = \frac{10^6}{60 n} \left(\frac{C}{P}\right)^p, \qquad \frac{C_0}{P_0} \ge f_s",
            r"\begin{aligned} \varnothing 40\,\text{H7}, \quad \varnothing 25^{+0{,}021}_{-0{,}000}, &\quad M12 \times 1{,}5 - 6\text{g} \\ \text{GD\&T Frame:} &\quad \boxed{\bigcirc \mid 0{,}02 \mid \text{A-B}} \end{aligned}",
        ],
        "theorem_kind": "Castigliano Theorem",
        "theorem_body": (
            "If total complementary strain energy $U_{\\text{int}}$ is expressed in terms of generalized nodal "
            "loads $P_k$, the corresponding elastic deflection equals $\\delta_k = \\partial U_{\\text{int}} / \\partial P_k$."
        ),
        "proof": (
            "Taking the first variation of quadratic strain energy under virtual load increment $\\delta P_k$ "
            "equates internal virtual complementary work directly with external displacement $\\delta_k\\,\\delta P_k$."
        ),
        "footnote": "See S. Timoshenko; Roloff/Matek; Gross/Hauger; DIN EN ISO 286 / 1101.",
        "iso_title_block": {
            "drawing_no": "DWG-ISO-7200-118",
            "title": "Flanged Bearing Housing",
            "material": "S355J2+N / EN-GJS-400-15",
            "tolerance": "ISO 2768-mK",
            "surface": "Ra 1,6 / Rz 6,3",
            "scale": "1:1",
        },
    },
    {
        "title": "Compressible Gas Dynamics, Control Loops, and Convection Heat Transfer",
        "section": "10",
        "prose": (
            "Consider steady quasi-one-dimensional isentropic flow of an ideal gas ($\\gamma = c_p / c_v$) "
            "alongside convective heat transfer correlations in dimensionless numbers $\\text{Re}$, $\\text{Nu}$, "
            "$\\text{Pr}$, and thermal conductivity $\\lambda$. Critical pressure $p_{\\text{krit}}$ limits mass "
            "flux $\\dot{m} = \\rho c A$ while gear stresses $\\sigma_F, \\sigma_H$ follow DIN 3990 ($m_n, z_1/z_2$)."
        ),
        "eqs": [
            r"\frac{T_0}{T} = 1 + \frac{\gamma - 1}{2} M^2, \qquad \frac{p_{\text{krit}}}{p_0} = \left(\frac{2}{\gamma + 1}\right)^{\frac{\gamma}{\gamma - 1}}, \qquad \text{Nu} = C\, \text{Re}^m \text{Pr}^n",
            r"\dot{m}_{\max} = \rho_0 a_0 A^* \left(\frac{2}{\gamma + 1}\right)^{\frac{\gamma + 1}{2(\gamma - 1)}}, \qquad G(s) = \frac{K e^{-s T_t}}{1 + s T_1}",
            r"\begin{aligned} \sigma_F &= \frac{F_t}{b\, m_n} Y_{Fa} Y_{Sa} Y_\varepsilon, & \sigma_H &= Z_H Z_E Z_\varepsilon \sqrt{\frac{F_t}{d_1 b} \frac{z_1/z_2 + 1}{z_1/z_2}} \end{aligned}",
        ],
        "theorem_kind": "Area-Velocity Relation",
        "theorem_body": (
            "In frictionless adiabatic duct flow, $\\frac{dA}{A} = (M^2 - 1) \\frac{dc}{c}$, so sonic transition "
            "$M = 1$ can occur exclusively at a geometric throat ($dA = 0$)."
        ),
        "proof": (
            "Combining continuity $d\\rho/\\rho + dc/c + dA/A = 0$ with Euler momentum $dp = -\\rho c\\,dc$ "
            "and acoustic speed $a^2 = dp/d\\rho$ yields $(M^2 - 1)\\,dc/c = dA/A$."
        ),
        "footnote": "Compare NACA Report 1135 (1953) and VDI-Waermeatlas / DIN 3990.",
    },
)

_ENGINEERING_TABLES: tuple[dict[str, Any], ...] = (
    {
        "caption": "Tabelle 1. Saettigungszustand von Wasser und Wasserdampf (VDI-Waermeatlas / Dubbel)",
        "headers": ("$p$ (bar)", "$t_s$ (deg C)", "$v'$ ($10^{-3}\\text{m}^3/\\text{kg}$)", "$v''$ ($\\text{m}^3/\\text{kg}$)", "$h'$ (kJ/kg)", "$h''$ (kJ/kg)", "$s'$ ($\\text{kJ}/(\\text{kg}\\cdot\\text{K})$)", "$s''$ ($\\text{kJ}/(\\text{kg}\\cdot\\text{K})$)"),
        "rows": (
            ("1,013", "99,97", "1,043", "1,6730", "419,1", "2675,6", "1,3069", "7,3541"),
            ("4,757", "150,00", "1,091", "0,3928", "632,2", "2746,5", "1,8418", "6,8379"),
            ("15,54", "200,00", "1,157", "0,1272", "852,3", "2792,0", "2,3305", "6,4302"),
            ("85,81", "300,00", "1,404", "0,0217", "1344,9", "2749,6", "3,2548", "5,7059"),
            ("$p_{\\text{krit}} = 220,64$", "373,95", "3,106", "0,0031", "2084,3", "2084,3", "4,4070", "4,4070"),
        ),
    },
    {
        "caption": "Tabelle 2. Werkstoffe und Stahlbezeichnungen nach DIN EN 10027",
        "headers": ("Werkstoff", "Norm / Nr.", "$R_m$ ($\\text{N}/\\text{mm}^2$)", "$R_{p0{,}2}$ ($\\text{N}/\\text{mm}^2$)", "Haerte / $\\alpha$ ($10^{-5}/\\text{K}$)"),
        "rows": (
            ("42CrMo4+QT", "1.7225 / EN 10083", "1000..1200", "750", "HRC 58..62 / 1,15"),
            ("S355J2+N", "1.0577 / EN 10025", "470..630", "355", "160 HB / 1,18"),
            ("X5CrNi18-10 (1.4301)", "1.4301 / EN 10088", "520..720", "210", "HRC 20 / 1,60"),
            ("EN AW-6082 T6", "3.2315 / EN 573", "310", "260", "95 HB / 2,34"),
            ("EN-GJS-400-15", "0.7040 / EN 1563", "400", "250", "135..180 HB / 1,20"),
        ),
    },
    {
        "caption": "Tabelle 3. DIN EN ISO 286 Passungen, Gewindetoleranzen & VDI-Waermeatlas Kenngroessen",
        "headers": ("Mass / Groesse", "Toleranz / Formel", "Oberflaeche / Wert", "Norm / Bezug", "Anmerkung"),
        "rows": (
            ("$\\varnothing 40\\,\\text{H7}/\\text{g6}$", "$+0{,}025 / -0{,}009$", "$R_a 1{,}6$, $R_z 6{,}3$", "DIN EN ISO 286", "Spielpassung"),
            ("$\\varnothing 25^{+0{,}021}_{-0{,}000}$", "Allgemein ISO 2768-mK", "$\\boxed{\\perp \\mid 0{,}05 \\mid \\text{A}}$", "DIN EN ISO 1101", "Rechtwinkligkeit"),
            ("$M12 \\times 1{,}5 - 6\\text{g}$", "VDI 2230 Kl. 10.9", "$F_M = 48{,}5\\,\\text{kN}$", "VDI 2230", "$M_A = 95\\,\\text{N}\\cdot\\text{m}$"),
            ("Re, Nu, Pr, $\\lambda$", "$\\text{Nu} = 0{,}023\\,\\text{Re}^{0{,}8}\\text{Pr}^{0{,}4}$", "$\\lambda = 0{,}606\\,\\text{W}/(\\text{m}\\cdot\\text{K})$", "VDI-Waermeatlas", "$\\Delta H^\\circ_f = -285{,}8\\,\\text{kJ/mol}$"),
        ),
    },
    {
        "caption": "Tabelle 4. Stueckliste (BOM) nach DIN EN ISO 7200 / 7573 & Profiltraeger",
        "headers": ("Pos.", "Menge", "Benennung", "Norm", "Werkstoff", "Masse (kg)"),
        "rows": (
            ("1", "1", "Getriebewelle $\\varnothing 40\\,\\text{H7}$", "DIN EN ISO 286", "42CrMo4+QT", "3,45"),
            ("2", "2", "Rillenkugellager $C=33{,}2\\,\\text{kN}$", "ISO 281 ($C_0=19{,}8$)", "100Cr6 (HRC 62)", "0,62"),
            ("3", "1", "Stirnrad $m_n=2{,}5, z_1/z_2=18/54$", "DIN 3990", "16MnCr5", "4,10"),
            ("4", "6", "Zylinderschraube $M12 \\times 1{,}5 - 6\\text{g}$", "VDI 2230 / 10.9", "Verguetungsstahl", "0,24"),
            ("5", "1", "Flanschgehaeuse ($w_{\\max}, I_y, W_y$)", "ISO 2768-mK", "EN-GJS-400-15", "8,90"),
        ),
    },
    {
        "caption": "Tabelle 5. Dimensionierung passiver & aktiver RC-Glieder (Tietze-Schenk)",
        "headers": ("Typ", "$R_1$ ($\\Omega$)", "$C_1$ ($\\mu\\text{F}$)", "$f_g$ (Hz)", "Daempfung $D$"),
        "rows": (
            ("RC-Tiefpass 1. Ordn.", "1,59e3", "0,10", "1000", "1,000"),
            ("Bessel TP 2. Ordn.", "1,00e4", "0,022", "612", "0,866"),
            ("Butterworth TP 2. Ordn.", "1,00e4", "0,015", "1061", "0,707"),
            ("Tschebyscheff 1 dB", "4,70e3", "0,047", "720", "0,522"),
        ),
    },
)

_PHYSICS_TABLES: tuple[dict[str, Any], ...] = (
    {
        "caption": "Table I. Measured Dispersion Parameters in Quartz and Rock Salt",
        "headers": ("Medium", "Line", "Wavelength (um)", "Refractive Index n"),
        "rows": (
            ("Quartz", "D1", "0.5896", "1.5442"),
            ("Quartz", "H-beta", "0.4861", "1.5497"),
            ("Rock Salt", "D1", "0.5896", "1.5443"),
            ("Fluorite", "C", "0.6563", "1.4325"),
        ),
    },
    {
        "caption": "Tabelle II. Beobachtete spezifische Waermen fester Koerper",
        "headers": ("Stoff", "Atomgewicht", "Temp. (K)", "c_v (cal/g-K)"),
        "rows": (
            ("Kupfer", "63.57", "290", "0.0910"),
            ("Silber", "107.88", "290", "0.0558"),
            ("Blei", "207.20", "290", "0.0306"),
            ("Diamant", "12.00", "290", "0.1128"),
        ),
    },
    {
        "caption": "Table III. Fundamental Constants in CGS Electrostatic Units",
        "headers": ("Quantity", "Symbol", "Value", "Units"),
        "rows": (
            ("Speed of Light", "c", "2.998e10", "cm/s"),
            ("Elementary Charge", "e", "4.774e-10", "esu"),
            ("Plancks Constant", "h", "6.55e-27", "erg-s"),
            ("Boltzmann Constant", "k", "1.372e-16", "erg/K"),
        ),
    },
)

# Built-in fallback math/physics formulas if offline or HF timeout
_BUILTIN_FORMULAS: tuple[str, ...] = (
    r"\int_{-\infty}^{\infty} e^{-\alpha x^2}\, dx = \sqrt{\frac{\pi}{\alpha}}",
    r"\sum_{k=0}^{n} \binom{n}{k} x^k y^{n-k} = (x + y)^n",
    r"\det(A - \lambda I) = \prod_{j=1}^{m} (\lambda_j - \lambda) = 0",
    r"\frac{\partial \psi}{\partial t} = \frac{i \hbar}{2m} \nabla^2 \psi - \frac{i}{\hbar} V(\mathbf{r}) \psi",
    r"\lim_{N \to \infty} \frac{1}{N} \sum_{k=1}^{N} \cos\!\left(\frac{2\pi m k}{N}\right) = \delta_{m,0}",
    r"\oint_{\partial S} \mathfrak{A} \cdot d\mathfrak{r} = \iint_S (\operatorname{rot} \mathfrak{A}) \cdot d\mathfrak{f}",
    r"\mathcal{L}\{f(t)\}(s) = \int_0^\infty e^{-st} f(t)\, dt",
    r"ds^2 = -\left(1 - \frac{2GM}{c^2 r}\right) c^2 dt^2 + \frac{dr^2}{1 - \frac{2GM}{c^2 r}} + r^2 d\Omega^2",
    r"\nabla \times (\nabla \times \mathbf{E}) = -\mu_0 \varepsilon_0 \frac{\partial^2 \mathbf{E}}{\partial t^2}",
    r"Z(\beta) = \sum_{n} g_n e^{-\beta E_n}, \qquad \langle E \rangle = -\frac{\partial \ln Z}{\partial \beta}",
    r"\frac{d^2 y}{dx^2} + p(x) \frac{dy}{dx} + q(x) y = 0",
    r"\Gamma(z) = \int_0^\infty t^{z-1} e^{-t}\, dt, \qquad \Gamma(z+1) = z \Gamma(z)",
)


def _clean_ascii_no_dash(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl_strict(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class _PoliteHttpFetcher:
    """Rate-limited urllib fetcher using official public APIs only (never bypasses blocks)."""

    def __init__(self, min_interval_s: float = 0.25, timeout_s: float = 20.0) -> None:
        self.min_interval_s = max(0.05, float(min_interval_s))
        self.timeout_s = max(2.0, float(timeout_s))
        self._lock = threading.Lock()
        self._last_by_host: dict[str, float] = {}

    def _wait_host(self, url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {url!r}")
        host = (parsed.hostname or "").lower()
        with self._lock:
            now = time.monotonic()
            prev = self._last_by_host.get(host, 0.0)
            wait = self.min_interval_s - (now - prev)
            if wait > 0.0:
                time.sleep(wait)
            self._last_by_host[host] = time.monotonic()
        return host

    def fetch_bytes(self, url: str, *, max_bytes: int = _MAX_IMAGE_BYTES) -> bytes:
        self._wait_host(url)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, image/jpeg, image/png, */*;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            chunks: list[bytes] = []
            tot = 0
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                tot += len(buf)
                if tot > max_bytes:
                    raise ValueError(f"Response exceeded {max_bytes}B cap from {url}")
                chunks.append(buf)
            return b"".join(chunks)

    def fetch_json(self, url: str) -> Any:
        raw = self.fetch_bytes(url, max_bytes=_MAX_JSON_BYTES)
        return json.loads(raw.decode("utf-8"))


def _parse_year(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, list) and val:
        val = val[0]
    m = re.search(r"\b(1[5-9]\d{2}|20\d{2})\b", str(val))
    return int(m.group(1)) if m else None


def _dir_bytes_used(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _normalize_scan_image(
    raw_bytes: bytes,
    out_path: Path,
    *,
    max_side: int = 1680,
    patch_align: int = 28,
) -> tuple[int, int, str]:
    """Decode, validate non-blank content, resize <= max_side, strip metadata, save JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < 300 or h < 300:
            raise ValueError(f"Scan too small: {w}x{h}")
        # Reject blank endpapers/flyleaves by checking grayscale contrast spread
        gray = rgb.convert("L")
        extrema = gray.getextrema()
        if (extrema[1] - extrema[0]) < 35:
            raise ValueError("Blank or low-contrast page skipped")

        if max(w, h) > max_side:
            scale = float(max_side) / float(max(w, h))
            new_w = max(patch_align, int(round((w * scale) / patch_align) * patch_align))
            new_h = max(patch_align, int(round((h * scale) / patch_align) * patch_align))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            w, h = rgb.size

        out_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        data = buf.getvalue()
        out_path.write_bytes(data)
        return int(w), int(h), _sha256_bytes(data)


def _extract_iiif_canvas_urls(manifest: Mapping[str, Any]) -> list[str]:
    urls: list[str] = []
    # IIIF v2
    for seq in manifest.get("sequences") or []:
        if not isinstance(seq, Mapping):
            continue
        for canvas in seq.get("canvases") or []:
            if not isinstance(canvas, Mapping):
                continue
            for img in canvas.get("images") or []:
                if not isinstance(img, Mapping):
                    continue
                res = img.get("resource") or {}
                if isinstance(res, Mapping):
                    u = res.get("@id") or res.get("id")
                    if isinstance(u, str) and u.startswith(("http://", "https://")):
                        urls.append(u)
    # IIIF v3
    for item in manifest.get("items") or []:
        if not isinstance(item, Mapping):
            continue
        for ap in item.get("items") or []:
            if not isinstance(ap, Mapping):
                continue
            for anno in ap.get("items") or []:
                if not isinstance(anno, Mapping):
                    continue
                body = anno.get("body") or {}
                if isinstance(body, Mapping):
                    u = body.get("id")
                    if isinstance(u, str) and u.startswith(("http://", "https://")):
                        urls.append(u)
    return urls


def _select_interior_indices(total: int, want: int) -> list[int]:
    if total <= 0 or want <= 0:
        return []
    lo = min(total - 1, max(0, int(total * 0.14)))
    hi = max(lo + 1, int(total * 0.88))
    span = max(1, hi - lo)
    step = max(1, span // want)
    picked = list(range(lo, hi, step))[:want]
    return picked


def _verify_open_or_pd_work(
    *,
    title: str = "",
    author: str = "",
    year: int | None = None,
    license_url: str = "",
    rights: str = "",
    possible_copyright_status: str = "",
    collection: str = "",
) -> tuple[bool, str, str]:
    """Verify whether a bibliographic work is public-domain or openly licensed.

    Returns (allowed, provenance_basis, normalized_license).
    Post-1924 works require an explicit PD/CC-BY/CC0/OA URL, US Federal Government
    PD authorship (NACA/NASA/NBS/NIST/Abramowitz & Stegun), or verified EU life+70
    PD classic authorship (death <= 1955) with plausible edition year.
    """
    lic_raw = " ".join(
        x.strip() for x in (license_url, rights, possible_copyright_status) if str(x or "").strip()
    )
    lic_lo = lic_raw.lower()
    coll_lo = str(collection or "").lower()
    author_lo = str(author or "").lower()
    title_lo = str(title or "").lower()
    haystack = f"{author_lo} {title_lo} {lic_lo}"

    # 1. Explicit CC0 / Public Domain Mark / CC-BY open licenses
    if any(
        tok in lic_lo
        for tok in (
            "creativecommons.org/publicdomain/zero",
            "creativecommons.org/publicdomain/mark",
            "publicdomain/zero",
            "publicdomain/mark",
            "cc0",
            "public_domain_mark",
        )
    ):
        return True, "explicit_public_domain_mark", license_url or "public_domain_mark_1.0"

    if "creativecommons.org/licenses/by" in lic_lo or "cc-by" in lic_lo or "cc by" in lic_lo:
        if "-nc" not in lic_lo and "noncommercial" not in lic_lo:
            return True, "explicit_cc_by_license", license_url or "cc_by"

    if "not_in_copyright" in lic_lo or "not in copyright" in lic_lo or "no known copyright" in lic_lo:
        if year is None or year <= 1978:
            return True, "archive_not_in_copyright", license_url or rights or "not_in_copyright"

    # 2. US Federal Government works (17 U.S.C. 105: NACA/NASA, NBS/NIST Abramowitz & Stegun, AEC)
    if coll_lo in ("nasa_ntrs", "ntrs") or any(tok in haystack for tok in _US_GOV_PD_TOKENS):
        return True, "us_gov_public_domain", license_url or "us_gov_17usc105_public_domain"

    # 3. US / global pre-1925 public domain
    if year is not None and year <= _MAX_YEAR_US_PUBLIC_DOMAIN:
        return True, "pre_1925_public_domain", license_url or "public_domain_pre_1925"

    # 4. Verified institutional open-access archives (NUMDAM / ETH e-periodica / GDZ / e-rara)
    if coll_lo in ("numdam_oa", "numdam"):
        if year is None or year <= 2005:
            return True, "numdam_open_access", license_url or "numdam_open_access_moving_wall"
    if coll_lo in ("e_periodica", "e_periodica_eth"):
        if year is None or year <= 1985:
            return True, "e_periodica_open_access", license_url or "eth_e_periodica_open_access"
    if coll_lo in ("gdz_goettingen", "e_rara_eth"):
        if year is not None and year <= 1945:
            return True, f"{coll_lo}_public_domain", license_url or "public_domain_mark_1.0"

    # 5. EU life+70 PD classics (Sommerfeld d.1951, Weber d.1913, Hilbert d.1943, Planck d.1947, Weyl d.1955)
    name_haystack = f"{author_lo} {title_lo}"
    for key, death_year in _EU_PD_CLASSIC_AUTHORS.items():
        if re.search(rf"\b{re.escape(key)}\b", name_haystack):
            if year is None or year <= 1965:
                return (
                    True,
                    f"eu_life_plus_70_pd_{key}_d{death_year}",
                    license_url or f"eu_public_domain_life_plus_70_{key}_d{death_year}",
                )

    return False, "unverified_post_1924", license_url or rights or "unknown"


def _extract_oai_pdf_candidates(
    xml_bytes: bytes,
    *,
    base_domain: str,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    """Safely parse OAI-PMH ListRecords XML into open-access PDF candidate dicts."""
    if b"<!DOCTYPE" in xml_bytes[:4096].upper() or b"<!ENTITY" in xml_bytes[:4096].upper():
        raise ValueError("Unsafe DTD/ENTITY declaration in XML response")
    root = ET.fromstring(xml_bytes)
    out: list[dict[str, Any]] = []
    for rec in root.iter():
        if not rec.tag.endswith("record"):
            continue
        title = ""
        creator = ""
        year: int | None = None
        rights = ""
        pdf_url = ""
        identifier = ""
        for elem in rec.iter():
            tag = elem.tag.rsplit("}", 1)[-1].lower()
            txt = (elem.text or "").strip()
            if not txt:
                continue
            if tag == "title" and not title:
                title = txt
            elif tag == "creator" and not creator:
                creator = txt
            elif tag == "date" and year is None:
                year = _parse_year(txt)
            elif tag == "rights":
                rights = f"{rights} {txt}".strip()
            elif tag == "identifier":
                if not identifier:
                    identifier = txt
                if ".pdf" in txt.lower() and txt.startswith(("http://", "https://")):
                    pdf_url = txt
                elif base_domain == "numdam" and txt.startswith("https://www.numdam.org/item/") and not pdf_url:
                    slug = txt.rstrip("/").rsplit("/", 1)[-1]
                    if slug:
                        pdf_url = f"https://www.numdam.org/item/{slug}.pdf"
        if pdf_url:
            out.append(
                {
                    "identifier": identifier or pdf_url.rsplit("/", 1)[-1],
                    "title": title or f"{base_domain} Open Access Article",
                    "author": creator or f"{base_domain} Author",
                    "year": year or 1955,
                    "rights": rights or f"{base_domain} Open Access",
                    "pdf_url": pdf_url,
                }
            )
            if len(out) >= max_items:
                break
    return out


def harvest_real_public_domain_scans(
    out_dir: Path,
    *,
    target_count: int = 140,
    max_dir_bytes: int = 550 * 1024 * 1024,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Harvest verified public-domain / open-access physics, math & engineering scans."""
    scans_dir = out_dir / "real_scans"
    scans_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    if offline or target_count <= 0:
        return manifest_rows

    fetcher = _PoliteHttpFetcher(min_interval_s=0.15, timeout_s=12.0)
    seen_sha: set[str] = set()
    bytes_used = 0
    pages_per_book = max(6, min(9, math.ceil(target_count / max(1, len(CURATED_IA_ITEMS)))))

    def _add_page_bytes(
        *,
        raw: bytes,
        page_url: str,
        source: str,
        identifier: str,
        title: str,
        author: str,
        year: int,
        lic: str,
        provenance: str,
        page_idx: int,
    ) -> bool:
        nonlocal bytes_used
        if len(manifest_rows) >= target_count or bytes_used >= max_dir_bytes:
            return False
        try:
            fname = f"{source}_{re.sub(r'[^A-Za-z0-9._-]+', '_', identifier)[:40]}_p{page_idx:04d}.jpg"
            dst = scans_dir / fname
            w, h, sha = _normalize_scan_image(raw, dst)
            if sha in seen_sha:
                dst.unlink(missing_ok=True)
                return False
            seen_sha.add(sha)
            bytes_used += dst.stat().st_size
            manifest_rows.append(
                {
                    "image": f"real_scans/{fname}",
                    "source": source,
                    "identifier": identifier,
                    "title": _clean_ascii_no_dash(title),
                    "author": _clean_ascii_no_dash(author),
                    "year": year,
                    "license": _clean_ascii_no_dash(lic),
                    "provenance": _clean_ascii_no_dash(provenance),
                    "page_url": page_url,
                    "width": w,
                    "height": h,
                    "sha256": sha,
                }
            )
            return True
        except Exception:
            return False

    def _add_page(
        *,
        img_url: str,
        source: str,
        identifier: str,
        title: str,
        author: str,
        year: int,
        lic: str,
        provenance: str,
        page_idx: int,
    ) -> bool:
        if len(manifest_rows) >= target_count or bytes_used >= max_dir_bytes:
            return False
        try:
            raw = fetcher.fetch_bytes(img_url)
        except Exception:
            return False
        return _add_page_bytes(
            raw=raw,
            page_url=img_url,
            source=source,
            identifier=identifier,
            title=title,
            author=author,
            year=year,
            lic=lic,
            provenance=provenance,
            page_idx=page_idx,
        )

    def _render_pdf_interior(
        *,
        pdf_url: str,
        source: str,
        identifier: str,
        title: str,
        author: str,
        year: int,
        lic: str,
        provenance: str,
        first_page: int = 2,
        last_page: int = 5,
    ) -> int:
        pdftoppm_bin = shutil.which("pdftoppm") or "/usr/bin/pdftoppm"
        if not Path(pdftoppm_bin).is_file():
            return 0
        added = 0
        pdf_bytes = fetcher.fetch_bytes(pdf_url, max_bytes=14 * 1024 * 1024)
        with tempfile.TemporaryDirectory(prefix="oa_pdf_") as td:
            td_p = Path(td)
            pdf_p = td_p / "doc.pdf"
            pdf_p.write_bytes(pdf_bytes)
            res = subprocess.run(
                [pdftoppm_bin, "-png", "-r", "150", "-f", str(first_page), "-l", str(last_page), str(pdf_p), str(td_p / "pg")],
                capture_output=True,
                text=True,
                timeout=35,
                check=False,
            )
            if res.returncode != 0:
                return 0
            for pg_i, png_f in enumerate(sorted(td_p.glob("pg-*.png")), start=first_page):
                if _add_page_bytes(
                    raw=png_f.read_bytes(),
                    page_url=pdf_url,
                    source=source,
                    identifier=identifier,
                    title=title,
                    author=author,
                    year=year,
                    lic=lic,
                    provenance=provenance,
                    page_idx=pg_i,
                ):
                    added += 1
        return added

    # 1. NASA NTRS official public API (NACA / NASA US-Gov Public Domain technical reports)
    ntrs_cap = min(18, max(6, target_count // 8))
    for nq in CURATED_NTRS_QUERIES:
        if len(manifest_rows) >= ntrs_cap or bytes_used >= max_dir_bytes:
            break
        try:
            ntrs_url = (
                "https://ntrs.nasa.gov/api/citations/search"
                f"?q={urllib.parse.quote(nq)}&distribution=PUBLIC&page[size]=4"
            )
            ntrs_json = fetcher.fetch_json(ntrs_url)
            for doc in ntrs_json.get("results") or []:
                if len(manifest_rows) >= ntrs_cap or bytes_used >= max_dir_bytes:
                    break
                doc_id = str(doc.get("id") or "")
                title_s = str(doc.get("title") or f"NACA Technical Report {doc_id}")
                yr = _parse_year(doc.get("distributionDate") or doc.get("publicationDate") or doc.get("created")) or 1952
                pdf_rel = ""
                for dl in doc.get("downloads") or []:
                    links = dl.get("links") or {}
                    if isinstance(links.get("pdf"), str) and links["pdf"]:
                        pdf_rel = links["pdf"]
                        break
                if not pdf_rel:
                    continue
                pdf_url = pdf_rel if pdf_rel.startswith("http") else f"https://ntrs.nasa.gov{pdf_rel}"
                try:
                    _render_pdf_interior(
                        pdf_url=pdf_url,
                        source="nasa_ntrs",
                        identifier=f"ntrs_{doc_id}",
                        title=title_s,
                        author="NASA / NACA",
                        year=yr,
                        lic="us_gov_17usc105_public_domain",
                        provenance="nasa_ntrs_api:us_gov_public_domain",
                        first_page=2,
                        last_page=4,
                    )
                except Exception:
                    continue
        except Exception as exc:
            print(f"[real_scans] skip NASA NTRS ({nq[:24]}): {type(exc).__name__}: {exc}", file=sys.stderr)

    # 2. GDZ Goettingen official IIIF manifests (sampled before IA fills quota)
    gdz_start = len(manifest_rows)
    gdz_cap = gdz_start + min(15, max(5, target_count // 9))
    for gdz in CURATED_GDZ_PPNS:
        if len(manifest_rows) >= min(target_count, gdz_cap) or bytes_used >= max_dir_bytes:
            break
        ppn = gdz["ppn"]
        try:
            iiif = fetcher.fetch_json(
                f"https://manifests.sub.uni-goettingen.de/iiif/presentation/{urllib.parse.quote(ppn)}/manifest"
            )
            title_s = str(iiif.get("label") or gdz["hint"])
            year = _parse_year(title_s) or 1915
            allowed, prov_basis, norm_lic = _verify_open_or_pd_work(
                title=title_s,
                author="Goettingen Digitalisierungszentrum",
                year=year,
                license_url=str(iiif.get("license") or ""),
                collection="gdz_goettingen",
            )
            if not allowed:
                continue
            canvas_urls = _extract_iiif_canvas_urls(iiif)
            for idx in _select_interior_indices(len(canvas_urls), 5):
                if len(manifest_rows) >= min(target_count, gdz_cap) or bytes_used >= max_dir_bytes:
                    break
                _add_page(
                    img_url=canvas_urls[idx],
                    source="gdz_goettingen",
                    identifier=ppn,
                    title=title_s,
                    author="Goettingen Digitalisierungszentrum",
                    year=year,
                    lic=norm_lic,
                    provenance=f"gdz_iiif:{prov_basis}",
                    page_idx=idx,
                )
        except Exception as exc:
            print(f"[real_scans] skip GDZ {ppn}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # 3. e-rara.ch ETH Zurich official IIIF manifests
    erara_start = len(manifest_rows)
    erara_cap = erara_start + min(14, max(4, target_count // 10))
    for er_id in CURATED_ERARA_IDS:
        if len(manifest_rows) >= min(target_count, erara_cap) or bytes_used >= max_dir_bytes:
            break
        try:
            iiif = fetcher.fetch_json(f"https://www.e-rara.ch/i3f/v20/{urllib.parse.quote(er_id)}/manifest")
            title_s = str(iiif.get("label") or f"e-rara {er_id}")
            year = _parse_year(title_s) or 1900
            allowed, prov_basis, norm_lic = _verify_open_or_pd_work(
                title=title_s,
                author="ETH Zurich e-rara",
                year=year,
                license_url=str(iiif.get("license") or ""),
                collection="e_rara_eth",
            )
            if not allowed:
                continue
            canvas_urls = _extract_iiif_canvas_urls(iiif)
            for idx in _select_interior_indices(len(canvas_urls), 7):
                if len(manifest_rows) >= min(target_count, erara_cap) or bytes_used >= max_dir_bytes:
                    break
                _add_page(
                    img_url=canvas_urls[idx],
                    source="e_rara_eth",
                    identifier=er_id,
                    title=title_s,
                    author="ETH Zurich e-rara",
                    year=year,
                    lic=norm_lic,
                    provenance=f"e_rara_iiif:{prov_basis}",
                    page_idx=idx,
                )
        except Exception as exc:
            print(f"[real_scans] skip e-rara {er_id}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # 4. NUMDAM official OAI-PMH open-access mathematical journals
    num_start = len(manifest_rows)
    num_cap = num_start + min(12, max(4, target_count // 12))
    for nset in CURATED_NUMDAM_SETS:
        if len(manifest_rows) >= min(target_count, num_cap) or bytes_used >= max_dir_bytes:
            break
        oai_url = (
            "https://www.numdam.org/oai?verb=ListRecords&metadataPrefix=oai_dc"
            f"&set={urllib.parse.quote(nset['set'])}"
        )
        try:
            xml_bytes = fetcher.fetch_bytes(oai_url, max_bytes=4 * 1024 * 1024)
            arts = _extract_oai_pdf_candidates(xml_bytes, base_domain="numdam", max_items=4)
            for art in arts:
                if len(manifest_rows) >= min(target_count, num_cap) or bytes_used >= max_dir_bytes:
                    break
                allowed, prov_basis, norm_lic = _verify_open_or_pd_work(
                    title=art["title"],
                    author=art["author"],
                    year=art["year"],
                    rights=art["rights"],
                    collection="numdam_oa",
                )
                if not allowed:
                    continue
                try:
                    _render_pdf_interior(
                        pdf_url=art["pdf_url"],
                        source="numdam_oa",
                        identifier=str(art["identifier"]),
                        title=str(art["title"]),
                        author=str(art["author"]),
                        year=int(art["year"]),
                        lic=norm_lic,
                        provenance=f"numdam_oai:{prov_basis}",
                        first_page=2,
                        last_page=4,
                    )
                except Exception:
                    continue
        except Exception as exc:
            print(f"[real_scans] skip NUMDAM {nset['set']}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # 5. ETH e-periodica official OAI-PMH (Schweizerische Bauzeitung / Engineering journals)
    ep_start = len(manifest_rows)
    ep_cap = ep_start + min(12, max(4, target_count // 12))
    for eset in CURATED_EPERIODICA_SETS:
        if len(manifest_rows) >= min(target_count, ep_cap) or bytes_used >= max_dir_bytes:
            break
        oai_url = (
            "https://www.e-periodica.ch/oai/dataprovider?verb=ListRecords&metadataPrefix=oai_dc"
            f"&set={urllib.parse.quote(eset['set'])}"
        )
        try:
            xml_bytes = fetcher.fetch_bytes(oai_url, max_bytes=4 * 1024 * 1024)
            arts = _extract_oai_pdf_candidates(xml_bytes, base_domain="e-periodica", max_items=4)
            for art in arts:
                if len(manifest_rows) >= min(target_count, ep_cap) or bytes_used >= max_dir_bytes:
                    break
                allowed, prov_basis, norm_lic = _verify_open_or_pd_work(
                    title=art["title"],
                    author=art["author"],
                    year=art["year"],
                    rights=art["rights"],
                    collection="e_periodica",
                )
                if not allowed:
                    continue
                try:
                    _render_pdf_interior(
                        pdf_url=art["pdf_url"],
                        source="e_periodica_eth",
                        identifier=str(art["identifier"]),
                        title=str(art["title"]),
                        author=str(art["author"]),
                        year=int(art["year"]),
                        lic=norm_lic,
                        provenance=f"e_periodica_oai:{prov_basis}",
                        first_page=2,
                        last_page=3,
                    )
                except Exception:
                    continue
        except Exception as exc:
            print(f"[real_scans] skip e-periodica {eset['set']}: {type(exc).__name__}: {exc}", file=sys.stderr)

    # 6. Internet Archive curated + advancedsearch fills remaining quota (5 pages/book across ~20 works)
    pages_per_book = 5
    ia_candidates: list[dict[str, str]] = list(CURATED_IA_ITEMS)
    try:
        adv_q = urllib.parse.quote(
            "mediatype:texts AND date:[1840 TO 1985] AND "
            "(subject:physics OR subject:mathematics OR subject:mechanics OR subject:engineering "
            "OR subject:thermodynamics OR subject:machinery OR creator:Sommerfeld OR creator:Hilbert "
            "OR creator:Planck OR creator:Weyl OR creator:Bach OR title:Huette "
            "OR title:Maschinenelemente OR collection:nasa OR title:NACA)"
        )
        adv_url = (
            f"https://archive.org/advancedsearch.php?q={adv_q}"
            "&fl[]=identifier&fl[]=title&fl[]=creator&fl[]=date&fl[]=year&fl[]=licenseurl&fl[]=rights"
            "&sort[]=downloads+desc&rows=65&output=json"
        )
        adv_json = fetcher.fetch_json(adv_url)
        known_ids = {x["id"] for x in ia_candidates}
        for doc in (adv_json.get("response") or {}).get("docs") or []:
            did = str(doc.get("identifier") or "").strip()
            dyr = _parse_year(doc.get("year") or doc.get("date"))
            creator_s = str(doc.get("creator") or "")
            title_s = str(doc.get("title") or did)
            allowed, _, _ = _verify_open_or_pd_work(
                title=title_s,
                author=creator_s,
                year=dyr,
                license_url=str(doc.get("licenseurl") or ""),
                rights=str(doc.get("rights") or ""),
            )
            if did and did not in known_ids and allowed:
                known_ids.add(did)
                ia_candidates.append({"id": did, "hint": title_s})
    except Exception as exc:
        print(f"[real_scans] IA advancedsearch skip: {type(exc).__name__}: {exc}", file=sys.stderr)

    for item in ia_candidates:
        if len(manifest_rows) >= target_count or bytes_used >= max_dir_bytes:
            break
        ia_id = item["id"]
        try:
            meta = fetcher.fetch_json(f"https://archive.org/metadata/{urllib.parse.quote(ia_id)}")
            md = meta.get("metadata") or {}
            year = _parse_year(md.get("date") or md.get("year"))
            title = str(md.get("title") or item["hint"])
            raw_creator = md.get("creator")
            if isinstance(raw_creator, list):
                author = ", ".join(str(x) for x in raw_creator if x)
            else:
                author = str(raw_creator or "Public Domain Author")
            lic_url = str(md.get("licenseurl") or "")
            rights_s = str(md.get("rights") or "")
            pcs_s = str(md.get("possible-copyright-status") or "")
            allowed, prov_basis, norm_lic = _verify_open_or_pd_work(
                title=title,
                author=author,
                year=year,
                license_url=lic_url,
                rights=rights_s,
                possible_copyright_status=pcs_s,
            )
            if not allowed or year is None:
                continue

            iiif = None
            for iiif_url in (
                f"https://iiif.archive.org/iiif/{urllib.parse.quote(ia_id)}/manifest.json",
                f"https://iiif.archive.org/iiif/2/{urllib.parse.quote(ia_id)}/manifest.json",
            ):
                try:
                    iiif = fetcher.fetch_json(iiif_url)
                    if isinstance(iiif, Mapping):
                        break
                except Exception:
                    continue
            if not isinstance(iiif, Mapping):
                continue
            canvas_urls = _extract_iiif_canvas_urls(iiif)
            if not canvas_urls:
                continue
            for idx in _select_interior_indices(len(canvas_urls), pages_per_book):
                if len(manifest_rows) >= target_count or bytes_used >= max_dir_bytes:
                    break
                raw_u = canvas_urls[idx]
                if "/full/full/" in raw_u:
                    raw_u = raw_u.replace("/full/full/", "/full/1024,/")
                _add_page(
                    img_url=raw_u,
                    source="internet_archive",
                    identifier=ia_id,
                    title=title,
                    author=author,
                    year=year,
                    lic=norm_lic,
                    provenance=f"ia_iiif:{prov_basis}",
                    page_idx=idx,
                )
        except Exception as exc:
            print(f"[real_scans] skip IA {ia_id}: {type(exc).__name__}: {exc}", file=sys.stderr)

    return manifest_rows


def _is_safe_compilable_formula(tex: str) -> bool:
    s = tex.strip()
    if len(s) < 6 or len(s) > 280:
        return False
    if "\u2014" in s or "\u2013" in s:
        return False
    # Reject dangerous TeX file/shell primitives or unmatched braces
    bad_tokens = (
        "\\input", "\\include", "\\write", "\\open", "\\read", "\\catcode",
        "\\def", "\\let", "\\csname", "\\usepackage", "\\documentclass",
        "\\includegraphics", "\\url", "\\href", "\\special", "%", "#",
    )
    if any(tok in s for tok in bad_tokens):
        return False
    depth = 0
    escaped = False
    for ch in s:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    # Balance \left / \right loosely
    if s.count("\\left") != s.count("\\right"):
        return False
    # Reject unbalanced \begin / \end
    begins = re.findall(r"\\begin\{([^}]+)\}", s)
    ends = re.findall(r"\\end\{([^}]+)\}", s)
    if sorted(begins) != sorted(ends):
        return False
    return True


def _hf_resolve_configs_and_splits(
    fetcher: _PoliteHttpFetcher,
    dataset: str,
    *,
    preferred: tuple[str, str] = ("default", "train"),
) -> list[tuple[str, str]]:
    """Query HF Datasets Server /splits API to discover valid (config, split) pairs."""
    pairs: list[tuple[str, str]] = []
    try:
        sp_json = fetcher.fetch_json(
            f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(dataset)}"
        )
        for sp in sp_json.get("splits") or []:
            cfg = str(sp.get("config") or "").strip()
            spl = str(sp.get("split") or "").strip()
            if cfg and spl and (cfg, spl) not in pairs:
                pairs.append((cfg, spl))
    except Exception:
        pass
    if not pairs:
        pairs.append(preferred)
    # Put train splits ahead of test/validation when multiple exist
    pairs.sort(key=lambda x: (0 if "train" in x[1].lower() else 1, x[0], x[1]))
    return pairs


def fetch_hf_latex_formulas(
    *,
    target_count: int = 280,
    offline: bool = False,
    probe_log: dict[str, Any] | None = None,
) -> list[str]:
    """Fetch public math/physics LaTeX formulas via Hugging Face Datasets Server REST API."""
    if offline:
        return list(_BUILTIN_FORMULAS)

    fetcher = _PoliteHttpFetcher(min_interval_s=0.15, timeout_s=15.0)
    formulas: list[str] = []
    seen: set[str] = set()
    sources = (
        ("lukbl/LaTeX-OCR-dataset", ("text", "latex_formula", "latex")),
        ("linxy/LaTeX_OCR", ("text", "latex_formula", "latex")),
        ("Tigran83/russian-university-math-handwriting", ("text", "latex", "formula", "label")),
        ("chengyewang/texocr", ("text", "latex", "code", "ground_truth")),
    )
    per_ds_formula_cap = max(80, target_count // 3)
    for ds, text_keys in sources:
        ds_added = 0
        ds_status = "skipped"
        ds_err = ""
        if len(formulas) >= target_count:
            if probe_log is not None:
                probe_log[ds] = {"status": "not_needed_quota_full", "formulas_added": 0}
            continue
        cfg_splits = _hf_resolve_configs_and_splits(fetcher, ds)
        for cfg, split in cfg_splits[:2]:
            if ds_added >= per_ds_formula_cap or len(formulas) >= target_count:
                break
            for offset in (0, 100, 200):
                if ds_added >= per_ds_formula_cap or len(formulas) >= target_count:
                    break
                url = (
                    "https://datasets-server.huggingface.co/rows"
                    f"?dataset={urllib.parse.quote(ds)}&config={urllib.parse.quote(cfg)}"
                    f"&split={urllib.parse.quote(split)}&offset={offset}&length=100"
                )
                try:
                    data = fetcher.fetch_json(url)
                except Exception as exc:
                    ds_err = f"{type(exc).__name__}: {exc}"
                    print(f"[hf_latex] skip {ds} ({cfg}/{split}): {ds_err}", file=sys.stderr)
                    break
                rows = data.get("rows") or []
                if not rows:
                    break
                ds_status = "ok"
                for entry in rows:
                    row = entry.get("row") or {}
                    raw_tex = None
                    for k in text_keys:
                        if isinstance(row.get(k), str) and row[k].strip():
                            raw_tex = row[k].strip()
                            break
                    if raw_tex is None:
                        continue
                    # Extract short inline/display math snippets if page-level texocr text was returned
                    candidates = [raw_tex]
                    if len(raw_tex) > 280:
                        candidates = re.findall(r"\$\$([^$]{8,260})\$\$", raw_tex) or re.findall(
                            r"\\\[([^\]]{8,260})\\\]", raw_tex
                        )
                    for cand in candidates:
                        cleaned = _clean_ascii_no_dash(cand.strip("$").strip())
                        if cleaned not in seen and _is_safe_compilable_formula(cleaned):
                            seen.add(cleaned)
                            formulas.append(cleaned)
                            ds_added += 1
                            if ds_added >= per_ds_formula_cap or len(formulas) >= target_count:
                                break
                    if ds_added >= per_ds_formula_cap or len(formulas) >= target_count:
                        break
        if probe_log is not None:
            probe_log[ds] = {
                "status": "ok" if ds_added > 0 or ds_status == "ok" else "unavailable",
                "formulas_added": ds_added,
                "error": ds_err,
            }

    # Ensure rich physics/math fallback formulas are always included too
    for fb in _BUILTIN_FORMULAS:
        if fb not in seen:
            seen.add(fb)
            formulas.append(fb)
    return formulas


def _tex_escape_text(text: str) -> str:
    return text.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _tex_escape_preserve_math(text: str) -> str:
    """Escape LaTeX special chars in prose while leaving $...$ inline math spans intact."""
    parts = re.split(r"(\$[^$]+\$)", text)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
        else:
            out.append(_tex_escape_text(part))
    return "".join(out)


def _build_vintage_page_spec(
    page_idx: int,
    *,
    is_eval: bool,
    formulas_pool: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    """Construct paired (LaTeX source, exact Markdown+LaTeX ground truth) for one page."""
    rng = random.Random(seed + page_idx * 7919 + (104729 if is_eval else 0))
    use_german = (page_idx % 2 == 0)
    era_mod = page_idx % 3

    if era_mod == 0:
        typographic_era = "pre_1925_antiqua"
        sec_pool = _GERMAN_SECTIONS if use_german else _ENGLISH_SECTIONS
        domain = "hist_physics_de" if use_german else "hist_math_en"
        journal_hdr = (
            f"Annalen der Physik. Folge 4, Bd. {30 + (page_idx % 25)}. ({1902 + (page_idx % 20)})."
            if use_german
            else f"Philosophical Transactions & Mathematical Proceedings ({1892 + (page_idx % 28)})."
        )
    elif era_mod == 1:
        typographic_era = "springer_teubner_1930_1980"
        sec_pool = _THEORETICAL_SECTIONS_DE if use_german else _THEORETICAL_SECTIONS_EN
        domain = "theoretical_physics_de" if use_german else "theoretical_physics_en"
        journal_hdr = (
            f"Zeitschrift fuer Physik / Springer Tracts, Bd. {120 + (page_idx % 60)}. ({1935 + (page_idx % 40)})."
            if use_german
            else f"Dover / Springer Monographs in Theoretical Physics ({1948 + (page_idx % 34)})."
        )
    else:
        typographic_era = "engineering_handbook_dubbel_huette"
        sec_pool = _ENGINEERING_SECTIONS_DE if use_german else _ENGINEERING_SECTIONS_EN
        domain = "engineering_de" if use_german else "engineering_en"
        journal_hdr = (
            f"Dubbel / Huette - Taschenbuch fuer Maschinenbau & Elektrotechnik ({1958 + (page_idx % 28)})."
            if use_german
            else f"Engineering Reference & NACA Technical Notes ({1946 + (page_idx % 36)})."
        )

    sec = sec_pool[rng.randrange(len(sec_pool))]
    layout = "2col" if (page_idx % 4 == 3) else "1col"
    profile = DEGRADATION_PROFILES[page_idx % len(DEGRADATION_PROFILES)]
    sec_num = (page_idx % 12) + 1
    eq_num_start = (page_idx % 20) + 1
    page_num = 12 + page_idx

    extra_eqs: list[str] = []
    if formulas_pool:
        idx_a = (page_idx * 2) % len(formulas_pool)
        idx_b = (page_idx * 2 + 1) % len(formulas_pool)
        extra_eqs.append(formulas_pool[idx_a])
        if idx_b != idx_a:
            extra_eqs.append(formulas_pool[idx_b])

    if era_mod == 2:
        tbl: dict[str, Any] | None = _ENGINEERING_TABLES[page_idx % len(_ENGINEERING_TABLES)]
    elif page_idx % 2 == 1:
        tbl = _PHYSICS_TABLES[page_idx % len(_PHYSICS_TABLES)]
    else:
        tbl = None

    # Exact LaTeX body
    tex_lines: list[str] = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,amssymb,bm,booktabs,multicol}",
        r"\usepackage[margin=2.0cm,top=2.2cm,bottom=2.2cm]{geometry}",
        r"\pagestyle{empty}",
        r"\setlength{\columnsep}{18pt}",
        r"\begin{document}",
        rf"\noindent\small\textit{{{_tex_escape_text(journal_hdr)}}} \hfill \textbf{{{page_num}}}\par\vspace{{4pt}}\hrule\vspace{{10pt}}",
    ]

    escaped_title = _tex_escape_text(str(sec["title"]))
    if layout == "2col":
        tex_lines.append(rf"\begin{{center}}\large\textbf{{{sec_num}. {escaped_title}}}\end{{center}}\vspace{{6pt}}")
        tex_lines.append(r"\begin{multicols}{2}")
    else:
        tex_lines.append(rf"\subsection*{{{sec_num}. {escaped_title}}}")

    tex_lines.append(sec["prose"] + r"\par\vspace{6pt}")
    md_lines: list[str] = [
        f"*{journal_hdr}* ({page_num})",
        "",
        f"## {sec_num}. {sec['title']}",
        "",
        sec["prose"],
        "",
    ]

    eq_counter = eq_num_start
    all_eqs = list(sec["eqs"]) + extra_eqs
    for eq_i, eq in enumerate(all_eqs, start=1):
        tag_str = f"{sec_num}.{eq_counter}" if era_mod in (1, 2) else str(eq_counter)
        tex_lines.append(r"\begin{equation}")
        tex_lines.append(rf"\tag{{{tag_str}}} {eq}")
        tex_lines.append(r"\end{equation}")
        md_lines.append(f"$$({tag_str})\\quad {eq}$$")
        eq_counter += 1

    md_lines.append("")
    tex_lines.append(rf"\vspace{{4pt}}\noindent\textbf{{{sec['theorem_kind']}.}} \textit{{{sec['theorem_body']}}}\par\vspace{{4pt}}")
    md_lines.append(f"**{sec['theorem_kind']}.** *{sec['theorem_body']}*")
    md_lines.append("")

    proof_hdr = "Beweis." if use_german else "Proof."
    tex_lines.append(rf"\noindent\textbf{{{proof_hdr}}} {sec['proof']}\par\vspace{{6pt}}")
    md_lines.append(f"**{proof_hdr}** {sec['proof']}")
    md_lines.append("")

    if layout == "2col":
        tex_lines.append(r"\end{multicols}")

    if tbl is not None:
        n_cols = len(tbl["headers"])
        col_spec = "l" + "r" * (n_cols - 1)
        tex_lines.append(r"\begin{center}\footnotesize")
        tex_lines.append(rf"\textbf{{{_tex_escape_preserve_math(tbl['caption'])}}}\\[4pt]")
        tex_lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
        tex_lines.append(r"\toprule")
        tex_lines.append(" & ".join(_tex_escape_preserve_math(h) for h in tbl["headers"]) + r" \\")
        tex_lines.append(r"\midrule")
        for r in tbl["rows"]:
            tex_lines.append(" & ".join(_tex_escape_preserve_math(c) for c in r) + r" \\")
        tex_lines.append(r"\bottomrule")
        tex_lines.append(r"\end{tabular}")
        tex_lines.append(r"\end{center}")

        md_lines.append(f"**{tbl['caption']}**")
        md_lines.append("")
        md_lines.append("| " + " | ".join(tbl["headers"]) + " |")
        md_lines.append("| " + " | ".join(["---"] * n_cols) + " |")
        for r in tbl["rows"]:
            md_lines.append("| " + " | ".join(r) + " |")
        md_lines.append("")

    tb = sec.get("iso_title_block")
    if isinstance(tb, Mapping):
        tex_lines.append(r"\vspace{4pt}\begin{center}\scriptsize")
        tex_lines.append(r"\begin{tabular}{|l|l|l|}")
        tex_lines.append(r"\hline")
        tex_lines.append(
            f"\\textbf{{DIN EN ISO 7200}} & Benennung: {_tex_escape_text(str(tb['title']))} & "
            f"Zeichn.-Nr.: {_tex_escape_text(str(tb['drawing_no']))} \\\\"
        )
        tex_lines.append(r"\hline")
        tex_lines.append(
            f"Werkstoff: {_tex_escape_text(str(tb['material']))} & Toleranz: {_tex_escape_text(str(tb['tolerance']))} & "
            f"Oberfl.: {_tex_escape_text(str(tb['surface']))} ({_tex_escape_text(str(tb['scale']))}) \\\\"
        )
        tex_lines.append(r"\hline")
        tex_lines.append(r"\end{tabular}\end{center}")

        md_lines.append(
            f"**DIN EN ISO 7200 Title Block:** {tb['drawing_no']} | {tb['title']} | "
            f"Werkstoff: {tb['material']} | {tb['tolerance']} | {tb['surface']} | Massstab {tb['scale']}"
        )
        md_lines.append("")

    tex_lines.append(rf"\vfill\noindent\rule{{0.42\linewidth}}{{0.4pt}}\\[2pt]\footnotesize {_tex_escape_preserve_math(sec['footnote'])}")
    tex_lines.append(r"\end{document}")

    md_lines.append(f"> {sec['footnote']}")
    return {
        "page_idx": page_idx,
        "domain": domain,
        "typographic_era": typographic_era,
        "layout": layout,
        "degradation_profile": profile,
        "provenance": f"synthetic_latex_rendered:{typographic_era}",
        "tex_source": "\n".join(tex_lines) + "\n",
        "markdown_latex": _clean_ascii_no_dash("\n".join(md_lines).strip()),
    }


def apply_vintage_degradation(
    png_path: Path,
    out_jpg: Path,
    *,
    profile: str,
    seed: int,
    bleed_ghost: Image.Image | None = None,
) -> tuple[int, int, str]:
    """Apply deterministic aged-book degradation and save clean JPEG (0 EXIF/tEXt leaks)."""
    rng = random.Random(seed)
    with Image.open(png_path) as raw_im:
        gray = raw_im.convert("L")
    w, h = gray.size

    if profile == "clean_archive_1920":
        paper_rgb = (247, 241, 224)
        ink_rgb = (26, 24, 22)
        skew = rng.uniform(-0.45, 0.45)
        blur_r = 0.25
        noise_alpha = 0.03
        gutter_strength = 0.08
        fox_count = 3
        jpeg_q = 90
    elif profile == "yellowed_annalen_1905":
        paper_rgb = (238, 222, 186)
        ink_rgb = (36, 30, 24)
        skew = rng.uniform(-1.1, 1.1)
        blur_r = 0.40
        noise_alpha = 0.06
        gutter_strength = 0.16
        fox_count = 10
        jpeg_q = 84
    elif profile == "bleedthrough_paperback_1912":
        paper_rgb = (235, 221, 192)
        ink_rgb = (38, 33, 28)
        skew = rng.uniform(-1.3, 1.3)
        blur_r = 0.42
        noise_alpha = 0.06
        gutter_strength = 0.18
        fox_count = 12
        jpeg_q = 82
    elif profile == "skewed_gutter_scan_1895":
        paper_rgb = (231, 214, 178)
        ink_rgb = (40, 34, 26)
        skew = rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.8)
        blur_r = 0.45
        noise_alpha = 0.07
        gutter_strength = 0.28
        fox_count = 14
        jpeg_q = 80
    elif profile == "springer_yellowed_1965":
        paper_rgb = (243, 232, 204)
        ink_rgb = (30, 28, 26)
        skew = rng.uniform(-0.75, 0.75)
        blur_r = 0.30
        noise_alpha = 0.04
        gutter_strength = 0.13
        fox_count = 5
        jpeg_q = 87
    elif profile == "dover_paperback_1974":
        paper_rgb = (240, 228, 198)
        ink_rgb = (34, 31, 28)
        skew = rng.uniform(-0.9, 0.9)
        blur_r = 0.35
        noise_alpha = 0.05
        gutter_strength = 0.20
        fox_count = 6
        jpeg_q = 83
    elif profile == "teubner_mono_1952":
        paper_rgb = (237, 226, 196)
        ink_rgb = (32, 28, 24)
        skew = rng.uniform(-0.85, 0.85)
        blur_r = 0.34
        noise_alpha = 0.05
        gutter_strength = 0.15
        fox_count = 7
        jpeg_q = 85
    else:  # foxed_library_microfilm_1888
        paper_rgb = (226, 209, 174)
        ink_rgb = (44, 37, 30)
        skew = rng.uniform(-1.5, 1.5)
        blur_r = 0.50
        noise_alpha = 0.09
        gutter_strength = 0.22
        fox_count = 22
        jpeg_q = 78

    # Subtle letterpress ink spread before tinting
    if blur_r > 0.0:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # Map grayscale [0..255] linearly between ink_rgb and paper_rgb via ImageOps/point LUT
    lut_r = [int(ink_rgb[0] + (paper_rgb[0] - ink_rgb[0]) * (i / 255.0)) for i in range(256)]
    lut_g = [int(ink_rgb[1] + (paper_rgb[1] - ink_rgb[1]) * (i / 255.0)) for i in range(256)]
    lut_b = [int(ink_rgb[2] + (paper_rgb[2] - ink_rgb[2]) * (i / 255.0)) for i in range(256)]
    tinted = Image.merge("RGB", (gray.point(lut_r), gray.point(lut_g), gray.point(lut_b)))

    # Paper fiber noise
    noise = Image.effect_noise((w, h), 18.0).convert("RGB")
    tinted = Image.blend(tinted, noise, noise_alpha)

    # Subtle reverse-page bleed-through (mirrored faint text kept light so equations stay sharp)
    if bleed_ghost is not None:
        ghost_l = bleed_ghost.resize((w, h), Image.Resampling.BILINEAR).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ghost_tint = Image.merge(
            "RGB",
            (
                ghost_l.point(lambda p: int(238 + (p / 255.0) * 17)),
                ghost_l.point(lambda p: int(232 + (p / 255.0) * 23)),
                ghost_l.point(lambda p: int(222 + (p / 255.0) * 33)),
            ),
        )
        tinted = ImageChops.multiply(tinted, ghost_tint)

    # Book-binding gutter shadow along left or right edge
    on_left = (seed % 2 == 0)
    gutter_w = max(24, int(w * 0.13))
    strip = Image.new("L", (w, 1), 255)
    for x in range(gutter_w):
        frac = 1.0 - (x / float(gutter_w))
        shade = int(255 * (1.0 - gutter_strength * (frac * frac)))
        px = x if on_left else (w - 1 - x)
        strip.putpixel((px, 0), max(140, min(255, shade)))
    gutter_mask = strip.resize((w, h), Image.Resampling.NEAREST).convert("RGB")
    tinted = ImageChops.multiply(tinted, gutter_mask)

    # Slight foxing speckles
    if fox_count > 0:
        draw = ImageDraw.Draw(tinted)
        for _ in range(fox_count):
            fx = rng.randint(12, max(13, w - 13))
            fy = rng.randint(12, max(13, h - 13))
            rad = rng.randint(1, 3)
            col = (
                max(120, paper_rgb[0] - rng.randint(35, 70)),
                max(105, paper_rgb[1] - rng.randint(40, 75)),
                max(80, paper_rgb[2] - rng.randint(45, 80)),
            )
            draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill=col)

    # Slight scan skew
    if abs(skew) > 0.05:
        tinted = tinted.rotate(skew, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=paper_rgb)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    tinted.save(buf, format="JPEG", quality=jpeg_q, optimize=True)
    data = buf.getvalue()
    out_jpg.write_bytes(data)
    return int(w), int(h), _sha256_bytes(data)


def _compile_tex_and_render_png(
    tex_source: str,
    *,
    dpi: int = 200,
    tex_bin: str = "/usr/bin/pdflatex",
    pdftoppm_bin: str = "/usr/bin/pdftoppm",
) -> bytes:
    """Compile LaTeX source to PDF and rasterize page 1 to PNG bytes inside a temp dir."""
    with tempfile.TemporaryDirectory(prefix="hist_tex_") as td:
        td_p = Path(td)
        tex_file = td_p / "page.tex"
        tex_file.write_text(tex_source, encoding="utf-8")
        res = subprocess.run(
            [tex_bin, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "page.tex"],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        pdf_file = td_p / "page.pdf"
        if res.returncode != 0 or not pdf_file.is_file():
            raise RuntimeError(f"{Path(tex_bin).name} failed (rc={res.returncode}): {res.stdout[-400:]}")
        ppm_res = subprocess.run(
            [pdftoppm_bin, "-png", "-r", str(int(dpi)), "-singlefile", "page.pdf", "page"],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        png_file = td_p / "page.png"
        if ppm_res.returncode != 0 or not png_file.is_file():
            raise RuntimeError(f"pdftoppm failed (rc={ppm_res.returncode}): {ppm_res.stderr[-300:]}")
        return png_file.read_bytes()


def _resolve_tex_binaries(tex_engine: str) -> tuple[str, str]:
    pdftoppm = shutil.which("pdftoppm") or "/usr/bin/pdftoppm"
    if not Path(pdftoppm).is_file():
        raise FileNotFoundError(f"pdftoppm not found at {pdftoppm}")
    if tex_engine == "xelatex":
        tex_bin = shutil.which("xelatex") or "/usr/bin/xelatex"
    else:
        tex_bin = shutil.which("pdflatex") or "/usr/bin/pdflatex"
    if not Path(tex_bin).is_file():
        alt = shutil.which("xelatex" if "pdflatex" in tex_bin else "pdflatex")
        if alt and Path(alt).is_file():
            tex_bin = alt
        else:
            raise FileNotFoundError(f"LaTeX compiler not found at {tex_bin}")
    return tex_bin, pdftoppm


def build_vintage_latex_corpus(
    out_dir: Path,
    *,
    total_pages: int = 340,
    eval_ratio: float = 0.15,
    dpi: int = 200,
    seed: int = 42,
    tex_engine: str = "pdflatex",
    workers: int = 4,
    offline: bool = False,
    probe_log: dict[str, Any] | None = None,
    allow_fallback: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile and degrade strictly disjoint train & eval Vintage Book LaTeX pages."""
    tex_bin, pdftoppm_bin = _resolve_tex_binaries(tex_engine)
    vdir = out_dir / "vintage_latex"
    img_dir = vdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    all_formulas = fetch_hf_latex_formulas(target_count=280, offline=offline, probe_log=probe_log)
    # Partition formulas strictly into disjoint train vs eval pools before page synthesis
    train_formulas: list[str] = []
    eval_formulas: list[str] = []
    for idx, f in enumerate(all_formulas):
        if idx % 5 == 0 and len(eval_formulas) < max(8, len(all_formulas) // 4):
            eval_formulas.append(f)
        else:
            train_formulas.append(f)
    if not eval_formulas:
        eval_formulas = list(_BUILTIN_FORMULAS[:4])
    if not train_formulas:
        train_formulas = list(_BUILTIN_FORMULAS[4:])

    n_eval = max(1, int(round(total_pages * eval_ratio))) if total_pages >= 2 else 0
    n_train = max(1, total_pages - n_eval)

    specs: list[tuple[str, dict[str, Any]]] = []
    for i in range(n_train):
        specs.append(
            ("train", _build_vintage_page_spec(i, is_eval=False, formulas_pool=train_formulas, seed=seed))
        )
    for j in range(n_eval):
        # Use offset index so even section+prose combinations stay separated cleanly
        specs.append(
            ("eval", _build_vintage_page_spec(j + 10000, is_eval=True, formulas_pool=eval_formulas, seed=seed))
        )

    # First render a tiny ghost page for subtle reverse-page bleed-through
    ghost_spec = _build_vintage_page_spec(99999, is_eval=False, formulas_pool=_BUILTIN_FORMULAS[:2], seed=seed)
    ghost_png = _compile_tex_and_render_png(ghost_spec["tex_source"], dpi=120, tex_bin=tex_bin, pdftoppm_bin=pdftoppm_bin)
    with Image.open(io.BytesIO(ghost_png)) as g_im:
        bleed_ghost = g_im.convert("L").copy()

    def _build_one(item: tuple[int, str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
        global_idx, split, spec = item
        try:
            png_bytes = _compile_tex_and_render_png(
                spec["tex_source"], dpi=dpi, tex_bin=tex_bin, pdftoppm_bin=pdftoppm_bin
            )
        except Exception:
            if not allow_fallback:
                raise
            # Fallback using guaranteed built-in formulas if a scraped HF formula lacked an exotic package
            safe_spec = _build_vintage_page_spec(
                spec["page_idx"],
                is_eval=(split == "eval"),
                formulas_pool=_BUILTIN_FORMULAS[len(_BUILTIN_FORMULAS) // 2 :]
                if split == "eval"
                else _BUILTIN_FORMULAS[: len(_BUILTIN_FORMULAS) // 2],
                seed=seed + 17,
            )
            spec = safe_spec
            png_bytes = _compile_tex_and_render_png(
                spec["tex_source"], dpi=dpi, tex_bin=tex_bin, pdftoppm_bin=pdftoppm_bin
            )

        with tempfile.NamedTemporaryFile(suffix=".png") as tmp_png:
            tmp_png.write(png_bytes)
            tmp_png.flush()
            fname = f"{split}_{global_idx:04d}.jpg"
            out_jpg = img_dir / fname
            w, h, sha = apply_vintage_degradation(
                Path(tmp_png.name),
                out_jpg,
                profile=spec["degradation_profile"],
                seed=seed + global_idx * 131,
                bleed_ghost=bleed_ghost if "bleed" in spec["degradation_profile"] or (global_idx % 4 == 1) else None,
            )
        return split, {
            "image": f"vintage_latex/images/{fname}",
            "markdown_latex": spec["markdown_latex"],
            "domain": spec["domain"],
            "typographic_era": spec["typographic_era"],
            "layout": spec["layout"],
            "degradation_profile": spec["degradation_profile"],
            "provenance": spec["provenance"],
            "width": w,
            "height": h,
            "sha256": sha,
        }

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    indexed = [(idx, split, spec) for idx, (split, spec) in enumerate(specs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, int(workers)))) as pool:
        for res in pool.map(_build_one, indexed):
            if res is None:
                continue
            split, rec = res
            if split == "train":
                train_rows.append(rec)
            else:
                eval_rows.append(rec)

    # Strict disjointness check
    train_texts = {r["markdown_latex"] for r in train_rows}
    eval_rows = [r for r in eval_rows if r["markdown_latex"] not in train_texts]
    return train_rows, eval_rows


def _extract_hf_row_image_url(row: Mapping[str, Any]) -> str | None:
    for key in ("image", "img", "page_image", "schematic", "drawing", "png"):
        val = row.get(key)
        if isinstance(val, Mapping) and isinstance(val.get("src"), str):
            return val["src"]
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            return val
    return None


def harvest_hist_fraktur_samples(
    out_dir: Path,
    *,
    target_count: int = 120,
    offline: bool = False,
    probe_log: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fetch public historical German print / Fraktur / handwriting samples from HF & Zenodo."""
    fdir = out_dir / "hist_fraktur"
    img_dir = fdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    if offline or target_count <= 0:
        return rows_out

    fetcher = _PoliteHttpFetcher(min_interval_s=0.15, timeout_s=15.0)
    seen_sha: set[str] = set()
    sources = (
        ("fhswf/german_handwriting", ("text", "transcription", "label")),
        ("MiMe-MeMo/Corpus-v1.1", ("text", "transcription", "ground_truth")),
    )

    for ds, text_keys in sources:
        if len(rows_out) >= target_count:
            break
        ds_saved = 0
        ds_err = ""
        cfg_splits = _hf_resolve_configs_and_splits(fetcher, ds)
        for cfg, split in cfg_splits[:2]:
            if len(rows_out) >= target_count:
                break
            for offset in (0, 100, 200):
                if len(rows_out) >= target_count:
                    break
                url = (
                    "https://datasets-server.huggingface.co/rows"
                    f"?dataset={urllib.parse.quote(ds)}&config={urllib.parse.quote(cfg)}"
                    f"&split={urllib.parse.quote(split)}&offset={offset}&length=100"
                )
                try:
                    data = fetcher.fetch_json(url)
                except Exception as exc:
                    ds_err = f"{type(exc).__name__}: {exc}"
                    print(f"[hist_fraktur] skip {ds}: {ds_err}", file=sys.stderr)
                    break
                batch = data.get("rows") or []
                if not batch:
                    break
                for item in batch:
                    if len(rows_out) >= target_count:
                        break
                    row = item.get("row") or {}
                    img_u = _extract_hf_row_image_url(row)
                    if not img_u:
                        continue
                    txt = ""
                    for tk in text_keys:
                        if isinstance(row.get(tk), str) and row[tk].strip():
                            txt = _clean_ascii_no_dash(row[tk].strip())
                            break
                    try:
                        raw = fetcher.fetch_bytes(img_u, max_bytes=8 * 1024 * 1024)
                        with Image.open(io.BytesIO(raw)) as im:
                            rgb = im.convert("RGB")
                            w, h = rgb.size
                            buf = io.BytesIO()
                            rgb.save(buf, format="JPEG", quality=88, optimize=True)
                            jpg_bytes = buf.getvalue()
                        sha = _sha256_bytes(jpg_bytes)
                        if sha in seen_sha:
                            continue
                        seen_sha.add(sha)
                        fname = f"fraktur_{len(rows_out):04d}.jpg"
                        (img_dir / fname).write_bytes(jpg_bytes)
                        ds_saved += 1
                        rows_out.append(
                            {
                                "image": f"hist_fraktur/images/{fname}",
                                "text": txt,
                                "source": ds,
                                "split": split,
                                "provenance": f"hf_datasets_server:{ds}",
                                "width": int(w),
                                "height": int(h),
                                "sha256": sha,
                            }
                        )
                    except Exception:
                        continue
        if probe_log is not None:
            probe_log[ds] = {"status": "ok" if ds_saved > 0 else "unavailable", "rows_saved": ds_saved, "error": ds_err}

    # Optional Zenodo GT4HistOCR metadata probe (never pulls >30 MiB multi-GB tarballs)
    if len(rows_out) < target_count:
        try:
            zmeta = fetcher.fetch_json("https://zenodo.org/api/records/1344132")
            z_files = zmeta.get("files") or []
            small_files = [f for f in z_files if int(f.get("size") or 0) <= 30 * 1024 * 1024]
            if probe_log is not None:
                probe_log["zenodo:GT4HistOCR(1344132)"] = {
                    "status": "probed_oversize_archive_skipped" if not small_files else "probed_small_files_available",
                    "total_files": len(z_files),
                    "small_files": len(small_files),
                }
        except Exception as exc:
            if probe_log is not None:
                probe_log["zenodo:GT4HistOCR(1344132)"] = {
                    "status": "unavailable",
                    "error": f"{type(exc).__name__}: {exc}",
                }

    return rows_out


def harvest_hf_technical_samples(
    out_dir: Path,
    *,
    target_count: int = 80,
    max_dir_bytes: int = 220 * 1024 * 1024,
    offline: bool = False,
    probe_log: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Probe & stream technical OCR / schematic / engineering drawing HF datasets gracefully."""
    tdir = out_dir / "tech_drawings"
    img_dir = tdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict[str, Any]] = []
    if offline or target_count <= 0:
        return rows_out

    fetcher = _PoliteHttpFetcher(min_interval_s=0.15, timeout_s=15.0)
    seen_sha: set[str] = set()
    bytes_used = 0
    tech_sources = (
        ("chengyewang/texocr", ("text", "latex", "code", "ground_truth")),
        ("bshada/open-schematics", ("json", "components", "caption", "description", "text")),
        ("jcrzd/engineering-drawings-as1100", ("text", "caption", "label", "description", "annotations")),
        ("XUXU666/MechAtlas", ("text", "caption", "description", "question", "answer")),
    )
    per_ds_cap = max(12, target_count // len(tech_sources))

    for ds, text_keys in tech_sources:
        ds_saved = 0
        ds_err = ""
        if len(rows_out) >= target_count or bytes_used >= max_dir_bytes:
            if probe_log is not None:
                probe_log[ds] = {"status": "not_needed_quota_full", "rows_saved": 0}
            continue
        cfg_splits = _hf_resolve_configs_and_splits(fetcher, ds)
        for cfg, split in cfg_splits[:1]:
            batch: list[Any] = []
            for offset in (0, 8, 16, 24):
                if ds_saved >= per_ds_cap or len(rows_out) >= target_count or bytes_used >= max_dir_bytes:
                    break
                url = (
                    "https://datasets-server.huggingface.co/rows"
                    f"?dataset={urllib.parse.quote(ds)}&config={urllib.parse.quote(cfg)}"
                    f"&split={urllib.parse.quote(split)}&offset={offset}&length=8"
                )
                try:
                    data = fetcher.fetch_json(url)
                except Exception as exc:
                    ds_err = f"{type(exc).__name__}: {exc}"
                    print(f"[tech_drawings] skip {ds}: {ds_err}", file=sys.stderr)
                    break
                sub_batch = data.get("rows") or []
                if not sub_batch:
                    break
                batch.extend(sub_batch)
            for entry in batch:
                if ds_saved >= per_ds_cap or len(rows_out) >= target_count or bytes_used >= max_dir_bytes:
                    break
                row = entry.get("row") or {}
                img_u = _extract_hf_row_image_url(row)
                if not img_u:
                    continue
                txt = ""
                for tk in text_keys:
                    val = row.get(tk)
                    if isinstance(val, str) and val.strip():
                        txt = _clean_ascii_no_dash(val.strip()[:1200])
                        break
                    if isinstance(val, (dict, list)) and val:
                        txt = _clean_ascii_no_dash(json.dumps(val, ensure_ascii=False)[:1200])
                        break
                try:
                    raw = fetcher.fetch_bytes(img_u, max_bytes=12 * 1024 * 1024)
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = im.convert("RGB")
                        w, h = rgb.size
                        if w < 48 or h < 48:
                            continue
                        if max(w, h) > 1680:
                            sc = 1680.0 / float(max(w, h))
                            nw = max(28, int(round((w * sc) / 28) * 28))
                            nh = max(28, int(round((h * sc) / 28) * 28))
                            rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                            w, h = rgb.size
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=88, optimize=True)
                        jpg_bytes = buf.getvalue()
                    sha = _sha256_bytes(jpg_bytes)
                    if sha in seen_sha:
                        continue
                    seen_sha.add(sha)
                    fname = f"tech_{len(rows_out):04d}.jpg"
                    dst = img_dir / fname
                    dst.write_bytes(jpg_bytes)
                    bytes_used += len(jpg_bytes)
                    ds_saved += 1
                    rows_out.append(
                        {
                            "image": f"tech_drawings/images/{fname}",
                            "text": txt,
                            "source": ds,
                            "config": cfg,
                            "split": split,
                            "provenance": f"hf_datasets_server:{ds}",
                            "width": int(w),
                            "height": int(h),
                            "sha256": sha,
                        }
                    )
                except Exception:
                    continue
        if probe_log is not None:
            probe_log[ds] = {
                "status": "ok" if ds_saved > 0 else "unavailable",
                "rows_saved": ds_saved,
                "error": ds_err,
            }

    return rows_out


def build_preview_contact_sheet(
    out_dir: Path,
    real_rows: Sequence[Mapping[str, Any]],
    vintage_rows: Sequence[Mapping[str, Any]],
    *,
    out_path: Path | None = None,
) -> Path:
    """Create a 2x2 visual contact sheet (2 real historical scans + 2 vintage LaTeX pages)."""
    dst = out_path or (out_dir / "preview_samples.png")
    tile_w, tile_h = 680, 920
    pad = 24
    hdr_h = 34
    canvas_w = pad * 3 + tile_w * 2
    canvas_h = pad * 3 + (tile_h + hdr_h) * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 240, 234))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    slots: list[tuple[int, int, str, Path | None]] = []
    r0_row = real_rows[0] if len(real_rows) >= 1 else None
    r1_row = None
    if len(real_rows) >= 2:
        first_src = str(r0_row.get("source") or "") if r0_row else ""
        first_id = str(r0_row.get("identifier") or "") if r0_row else ""
        # Prefer a distinct book/archive (especially Bach / Huette / Abramowitz / NUMDAM / Maxwell)
        for cand in real_rows[1:]:
            if str(cand.get("source") or "") != first_src and str(cand.get("identifier") or "") != first_id:
                r1_row = cand
                break
        if r1_row is None:
            for cand in real_rows[1:]:
                if str(cand.get("identifier") or "") != first_id:
                    r1_row = cand
                    break
        if r1_row is None:
            r1_row = real_rows[-1]

    v0_row = vintage_rows[0] if len(vintage_rows) >= 1 else None
    v1_row = None
    if len(vintage_rows) >= 2:
        for cand in vintage_rows[1:]:
            if cand.get("typographic_era") == "engineering_handbook_dubbel_huette":
                v1_row = cand
                break
        if v1_row is None:
            v1_row = vintage_rows[-1]

    r0 = (out_dir / str(r0_row["image"])) if r0_row is not None else None
    r1 = (out_dir / str(r1_row["image"])) if r1_row is not None else r0
    v0 = (out_dir / str(v0_row["image"])) if v0_row is not None else None
    v1 = (out_dir / str(v1_row["image"])) if v1_row is not None else v0

    slots.append((0, 0, f"Real Scan 1: {str(r0_row.get('title', 'Public Domain'))[:46]}" if r0_row else "Real Scan 1 (offline placeholder)", r0))
    slots.append((1, 0, f"Real Scan 2: {str(r1_row.get('title', 'Public Domain'))[:46]}" if r1_row else "Real Scan 2 (offline placeholder)", r1))
    slots.append((0, 1, f"Vintage LaTeX 1 ({v0_row.get('degradation_profile', 'vintage')})" if v0_row else "Vintage LaTeX 1", v0))
    slots.append((1, 1, f"Vintage LaTeX 2 ({v1_row.get('degradation_profile', 'vintage')})" if v1_row else "Vintage LaTeX 2", v1))

    for col, row, caption, img_path in slots:
        x0 = pad + col * (tile_w + pad)
        y0 = pad + row * (tile_h + hdr_h + pad)
        draw.text((x0, y0 + 6), _clean_ascii_no_dash(caption), fill=(25, 28, 34), font=font)
        box_y = y0 + hdr_h
        draw.rectangle((x0 - 2, box_y - 2, x0 + tile_w + 1, box_y + tile_h + 1), outline=(90, 95, 105), width=2)
        if img_path is not None and img_path.is_file():
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
                tile_bg = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
                ox = (tile_w - rgb.width) // 2
                oy = (tile_h - rgb.height) // 2
                tile_bg.paste(rgb, (ox, oy))
                canvas.paste(tile_bg, (x0, box_y))
        else:
            draw.rectangle((x0, box_y, x0 + tile_w, box_y + tile_h), fill=(228, 224, 214))
            draw.text((x0 + 24, box_y + tile_h // 2), "No real scan fetched (offline mode)", fill=(80, 80, 80), font=font)

    dst.parent.mkdir(parents=True, exist_ok=True)
    # Save stripped PNG with zero tEXt/eXIf metadata chunks
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    dst.write_bytes(buf.getvalue())
    return dst


def run_dataset_build(
    out_dir: Path,
    *,
    real_count: int = 140,
    vintage_count: int = 340,
    fraktur_count: int = 120,
    tech_count: int = 80,
    eval_ratio: float = 0.15,
    dpi: int = 200,
    seed: int = 42,
    tex_engine: str = "pdflatex",
    workers: int = 4,
    offline: bool = False,
    dry_run: bool = False,
    allow_fallback: bool = True,
    reuse_real_scans: bool = False,
) -> dict[str, Any]:
    """Run the full Historical Physics, Math & Engineering OCR dataset build."""
    if dry_run:
        tex_bin, pdftoppm_bin = _resolve_tex_binaries(tex_engine)
        return {
            "dry_run": True,
            "out_dir": str(out_dir),
            "tex_bin": tex_bin,
            "pdftoppm_bin": pdftoppm_bin,
            "targets": {
                "real_scans": real_count,
                "vintage_latex": vintage_count,
                "hist_fraktur": fraktur_count,
                "tech_drawings": tech_count,
            },
            "offline": offline,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_probe_log: dict[str, Any] = {}

    real_manifest_p = out_dir / "real_scans_manifest.jsonl"
    real_rows: list[dict[str, Any]] = []
    if reuse_real_scans and real_manifest_p.is_file():
        loaded = [
            json.loads(line)
            for line in real_manifest_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        valid = [r for r in loaded if (out_dir / str(r.get("image") or "")).is_file()]
        if len(valid) >= real_count:
            real_rows = valid[:real_count]
    if not real_rows:
        real_rows = harvest_real_public_domain_scans(out_dir, target_count=real_count, offline=offline)
        _write_jsonl_strict(real_manifest_p, real_rows)

    train_rows, eval_rows = build_vintage_latex_corpus(
        out_dir,
        total_pages=vintage_count,
        eval_ratio=eval_ratio,
        dpi=dpi,
        seed=seed,
        tex_engine=tex_engine,
        workers=workers,
        offline=offline,
        probe_log=hf_probe_log,
        allow_fallback=allow_fallback,
    )
    _write_jsonl_strict(out_dir / "vintage_latex" / "train.jsonl", train_rows)
    _write_jsonl_strict(out_dir / "vintage_latex" / "eval.jsonl", eval_rows)

    fraktur_rows = harvest_hist_fraktur_samples(
        out_dir, target_count=fraktur_count, offline=offline, probe_log=hf_probe_log
    )
    _write_jsonl_strict(out_dir / "hist_fraktur" / "manifest.jsonl", fraktur_rows)

    tech_rows = harvest_hf_technical_samples(
        out_dir, target_count=tech_count, offline=offline, probe_log=hf_probe_log
    )
    _write_jsonl_strict(out_dir / "tech_drawings" / "manifest.jsonl", tech_rows)

    preview_path = build_preview_contact_sheet(out_dir, real_rows, train_rows)
    total_mib = round(_dir_bytes_used(out_dir) / (1024.0 * 1024.0), 2)

    era_counts: dict[str, int] = {}
    for rec in train_rows + eval_rows:
        era = str(rec.get("typographic_era") or "unknown")
        era_counts[era] = era_counts.get(era, 0) + 1

    real_sources: dict[str, int] = {}
    for rec in real_rows:
        src = str(rec.get("source") or "unknown")
        real_sources[src] = real_sources.get(src, 0) + 1

    summary = {
        "schema_version": "1.0.0",
        "dataset": "hist_math_phys_ocr",
        "out_dir": str(out_dir),
        "real_scans_count": len(real_rows),
        "real_scans_by_source": real_sources,
        "vintage_train_count": len(train_rows),
        "vintage_eval_count": len(eval_rows),
        "vintage_era_counts": era_counts,
        "hist_fraktur_count": len(fraktur_rows),
        "tech_drawings_count": len(tech_rows),
        "hf_probe_log": hf_probe_log,
        "disjoint_train_eval": not ({r["markdown_latex"] for r in train_rows} & {r["markdown_latex"] for r in eval_rows}),
        "preview_samples_png": str(preview_path),
        "total_size_mib": total_mib,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def run_self_test() -> int:
    """Fast local self-test compiling all 3 typographic eras, degrading, previewing, and checking licenses."""
    t0 = time.perf_counter()

    # Verify license/provenance policy checks
    ok_pre, _, _ = _verify_open_or_pd_work(title="Maxwell", author="Maxwell", year=1892)
    assert ok_pre is True
    ok_somm, prov_somm, _ = _verify_open_or_pd_work(title="Optics", author="Arnold Sommerfeld", year=1954)
    assert ok_somm is True and "eu_life_plus_70" in prov_somm
    ok_naca, prov_naca, _ = _verify_open_or_pd_work(title="NACA Report 1135", author="NACA", year=1953)
    assert ok_naca is True and prov_naca == "us_gov_public_domain"
    ok_cc, prov_cc, _ = _verify_open_or_pd_work(
        title="Modern CC Paper",
        author="J. Doe",
        year=2021,
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )
    assert ok_cc is True and prov_cc == "explicit_cc_by_license"
    bad_modern, _, _ = _verify_open_or_pd_work(title="Copyrighted Textbook", author="Unverified Author", year=1998)
    assert bad_modern is False
    assert _tex_escape_preserve_math("A & B $10^{-5}$ 50%") == r"A \& B $10^{-5}$ 50\%"

    with tempfile.TemporaryDirectory(prefix="hist_ocr_selftest_") as td:
        td_p = Path(td)
        summary = run_dataset_build(
            td_p,
            real_count=0,
            vintage_count=24,
            fraktur_count=0,
            tech_count=0,
            eval_ratio=0.25,
            dpi=150,
            seed=42,
            workers=6,
            offline=True,
            allow_fallback=False,
        )
        assert summary["vintage_train_count"] >= 6
        assert summary["vintage_eval_count"] >= 2
        assert summary["disjoint_train_eval"] is True
        eras = summary["vintage_era_counts"]
        assert eras.get("pre_1925_antiqua", 0) >= 1
        assert eras.get("springer_teubner_1930_1980", 0) >= 1
        assert eras.get("engineering_handbook_dubbel_huette", 0) >= 1
        train_p = td_p / "vintage_latex" / "train.jsonl"
        eval_p = td_p / "vintage_latex" / "eval.jsonl"
        assert train_p.is_file() and eval_p.is_file()
        for line in train_p.read_text(encoding="utf-8").splitlines() + eval_p.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            assert "\u2014" not in obj["markdown_latex"]
            assert "\u2013" not in obj["markdown_latex"]
            assert obj.get("typographic_era") in (
                "pre_1925_antiqua",
                "springer_teubner_1930_1980",
                "engineering_handbook_dubbel_huette",
            )
            assert obj.get("provenance")
            assert (td_p / obj["image"]).is_file()
        prev = td_p / "preview_samples.png"
        assert prev.is_file()
        raw_png = prev.read_bytes()
        assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"tEXt" not in raw_png and b"iTXt" not in raw_png and b"eXIf" not in raw_png

    dt = time.perf_counter() - t0
    print(f"[SELF-TEST PASS] all-3-eras pdflatex+pdftoppm+degradation+disjoint+license+preview OK in {dt:.2f}s")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build public-domain Historical Physics, Mathematics & Engineering OCR dataset."
    )
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"Dataset output directory (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--real-count", type=int, default=160, help="Target public-domain/OA book & report scan pages (default: 160)")
    ap.add_argument("--vintage-count", type=int, default=360, help="Target compiled vintage LaTeX pages across 3 eras (default: 360)")
    ap.add_argument("--fraktur-count", type=int, default=120, help="Target historical German Fraktur/handwriting samples (default: 120)")
    ap.add_argument("--tech-count", type=int, default=80, help="Target HF technical schematics/drawings/texocr samples (default: 80)")
    ap.add_argument("--count", type=int, default=None, help="Optional uniform override count per pillar")
    ap.add_argument("--eval-ratio", type=float, default=0.15, help="Fraction of vintage pages reserved for eval.jsonl (default: 0.15)")
    ap.add_argument("--dpi", type=int, default=200, help="pdftoppm render DPI for vintage LaTeX pages (default: 200)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--tex-engine", choices=["pdflatex", "xelatex"], default="pdflatex", help="LaTeX compiler (default: pdflatex)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel compilation/degradation workers (default: 4)")
    ap.add_argument("--offline", action="store_true", help="Skip network harvesting and build offline vintage pages only")
    ap.add_argument("--reuse-real-scans", action="store_true", help="Reuse existing verified real_scans_manifest.jsonl if complete")
    ap.add_argument("--dry-run", action="store_true", help="Validate TeX binaries and print build plan without writing")
    ap.add_argument("--self-test", action="store_true", help="Run fast pure-local self-test (<12s)")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    real_n = int(args.count) if args.count is not None else int(args.real_count)
    vint_n = int(args.count) if args.count is not None else int(args.vintage_count)
    frak_n = int(args.count) if args.count is not None else int(args.fraktur_count)
    tech_n = int(args.count) if args.count is not None else int(args.tech_count)

    res = run_dataset_build(
        Path(args.out_dir),
        real_count=real_n,
        vintage_count=vint_n,
        fraktur_count=frak_n,
        tech_count=tech_n,
        eval_ratio=float(args.eval_ratio),
        dpi=int(args.dpi),
        seed=int(args.seed),
        tex_engine=str(args.tex_engine),
        workers=int(args.workers),
        offline=bool(args.offline),
        dry_run=bool(args.dry_run),
        reuse_real_scans=bool(args.reuse_real_scans),
    )
    print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
