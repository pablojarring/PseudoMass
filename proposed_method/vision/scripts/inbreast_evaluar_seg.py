"""D4: ejecuta `evaluar_seg` con INbreast en el lugar de CDD-CESM, sin tocar el codigo congelado.

`evaluar_seg --cesm` llama a `cdd_cesm.cargar`; aqui ese nombre apunta a `inbreast` (misma interfaz). En las salidas de esta
carpeta la clave `cesm_val_ext` ES INbreast `val_ext`. [INbreast: permiso en tramite]
"""
import sys

import massfeat.autonomo.externas as paquete
from massfeat.autonomo.externas import inbreast

sys.modules[paquete.__name__ + ".cdd_cesm"] = inbreast
paquete.cdd_cesm = inbreast

from massfeat.autonomo import evaluar_seg  # noqa: E402

evaluar_seg.main()
