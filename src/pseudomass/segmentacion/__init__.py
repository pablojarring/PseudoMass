"""Fase 2: segmentacion de cada masa detectada.

U-Net con pseudo-mascaras de SAM sobre las cajas anotadas de VinDr-Mammo (`pseudo_sam.py` + `entrenar_seg.py`).
El conjunto final `c_saml` promedia las probabilidades de 4 semillas.
"""
