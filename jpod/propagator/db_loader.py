import re
import numpy as np
import pandas as pd


class AsteroidDatabase:

    def __init__(self, csv_path):
        # Carica solo le colonne necessarie per risparmiare RAM su 800k righe
        cols = ["designation", "epoch_mjd_tdt", "H", "x", "y", "z", "vx", "vy", "vz"] + [
            f"cov_cart_{i}{j}" for i in range(1, 7) for j in range(i, 7)
        ]
        self.df = pd.read_csv(csv_path, usecols=cols)
        # Indicizza per designation come stringa per lookup O(1)
        self.df["designation"] = self.df["designation"].astype(str).str.strip()
        self.df.set_index("designation", inplace=True)

    def match_from_skybot(self, skybot_table):
        """
        Prende la tabella di output di query_skybot() e restituisce il sottoinsieme
        del database matchato (solo asteroidi numerati presenti nel CSV).
        """
        matched_ids = []
        skybot_mapping = {}  # Mappa designation_db -> riga skybot

        for row in skybot_table:
            num = str(row["Number"]).strip()
            name = str(row["Name"]).strip()

            # 1. Se SkyBoT ha già estratto il numero (es. '433')
            candidate = num if num.isdigit() else None

            # 2. Altrimenti cerca un numero tra parentesi o all'inizio del nome: es. '(433) Eros' -> '433'
            if candidate is None:
                m = re.match(r"^\(?(\d+)\)?\b", name)
                if m:
                    candidate = m.group(1)

            # 3. Se è una designazione provvisoria (es. '2024 YR4'), candidate resta None
            if candidate and candidate in self.df.index:
                matched_ids.append(candidate)
                skybot_mapping[candidate] = row

        if not matched_ids:
            return pd.DataFrame(), {}

        # Estrazione istantanea delle sole righe trovate
        matched_df = self.df.loc[matched_ids].copy()
        return matched_df, skybot_mapping
