from .uci_hapt import load_uci_hapt
from .wisdm2019 import load_wisdm2019
from .pamap2 import load_pamap2
from .mhealth import load_mhealth

LOADERS = {
    "uci_hapt": load_uci_hapt,
    "wisdm2019": load_wisdm2019,
    "pamap2": load_pamap2,
    "mhealth": load_mhealth,
}
