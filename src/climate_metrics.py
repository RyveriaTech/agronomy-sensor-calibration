# ==============================================================================
# Développé par Smail Samy
#
# Fourni en l’état, sans garantie. L’utilisateur est responsable de l’évaluation,
# de l’adaptation et de l’utilisation de ce code dans son environnement. Dans les
# limites permises par la loi applicable, l’auteur décline toute responsabilité pour
# les dommages résultant de son utilisation.
# ==============================================================================

"""
Tools Open WebUI — Serres de Marcel
Accès temps réel : Prometheus, Supabase (12 tables), Grafana
"""

import base64
import json
import urllib.parse
import urllib.request
from datetime import datetime


class Tools:
    """Outils d'accès aux données IoT des Serres de Marcel."""

    PROMETHEUS = "http://sdm-prometheus:9090"
    SUPABASE   = "http://supabase-kong:8000"
    GRAFANA    = "http://sdm-grafana:3000"
    SB_KEY     = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJyb2xlIjoic2VydmljZV9yb2xlIiwiaXNzIjoic3VwYWJhc2UiLCJpYXQiOjE3"
        "Nzg2MjQ1MzIsImV4cCI6NDA3MDkwODgwMH0."
        "dRCpnb1tND8ypxcWvsB6mU8S6Jqnt7zrBRzmekbwc0o"
    )
    GF_AUTH    = base64.b64encode(b"admin:SerresGrafana2026!").decode()

    # ── helpers ────────────────────────────────────────────────
    def _get(self, url: str, headers: dict | None = None) -> dict | list | str:
        req = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                body = r.read().decode()
                try:
                    return json.loads(body)
                except Exception:
                    return body
        except Exception as e:
            return {"error": str(e)}

    def _prom(self, query: str) -> dict | list | str:
        url = f"{self.PROMETHEUS}/api/v1/query?query={urllib.parse.quote(query)}"
        return self._get(url)

    def _sb(self, table: str, params: str = "") -> list | dict:
        url = f"{self.SUPABASE}/rest/v1/{table}?{params}"
        hdrs = {"apikey": self.SB_KEY, "Authorization": f"Bearer {self.SB_KEY}"}
        return self._get(url, hdrs)

    def _gf(self, path: str) -> dict | list:
        return self._get(f"{self.GRAFANA}{path}", {"Authorization": f"Basic {self.GF_AUTH}"})

    # ══════════════════════════════════════════════════════════
    # PROMETHEUS — métriques ESP32 temps réel
    # ══════════════════════════════════════════════════════════

    def get_sensor_values(self, device: str = "") -> str:
        """
        Retourne les valeurs capteurs en temps réel depuis Prometheus.

        :param device: Nom du device (ex: "Serre1-A1"). Vide = tous les devices.
        :return: Températures, humidités, CO2, lux et humidité sol actuels.

        Devices disponibles : TriChap1-B4, TriChap2-B5, BiChap1-B1, BiChap2-B2,
        BiChapFond-B8, Quintuple-B6, TunnelFraisier-B7, Serre1-A1, Serre2-A2, Serre3-A3
        """
        filt = f'{{device="{device}"}}' if device else ""
        metrics = {
            "Temp °C":     f"esp32_temperature_celsius{filt}",
            "Humidité %":  f"esp32_humidity_percent{filt}",
            "CO2 ppm":     f"esp32_co2_ppm{filt}",
            "Lux":         f"esp32_lux{filt}",
            "Sol %":       f"esp32_soil_moisture_percent{filt}",
        }
        title = f"Capteurs — {device or 'tous les devices'}"
        lines = [f"=== {title} ==="]
        for label, q in metrics.items():
            r = self._prom(q)
            if isinstance(r, dict) and r.get("status") == "success":
                items = r["data"].get("result", [])
                for it in sorted(items, key=lambda x: x.get("metric", {}).get("device", "")):
                    dev = it.get("metric", {}).get("device", "?")
                    val = it.get("value", [None, "N/A"])[1]
                    lines.append(f"  {dev} | {label}: {val}")
            else:
                lines.append(f"  {label}: indisponible")
        return "\n".join(lines)

    def query_prometheus(self, promql: str) -> str:
        """
        Exécute une requête PromQL personnalisée.

        :param promql: Requête PromQL, ex: 'esp32_co2_ppm > 1500'
        :return: Résultats de la requête.
        """
        r = self._prom(promql)
        if isinstance(r, dict) and r.get("status") == "success":
            items = r["data"].get("result", [])
            if not items:
                return f"Aucun résultat pour: {promql}"
            lines = [f"PromQL: {promql} ({len(items)} résultats)"]
            for it in items[:20]:
                labels = {k: v for k, v in it.get("metric", {}).items() if k != "__name__"}
                val = it.get("value", [None, "N/A"])[1]
                lines.append(f"  {labels} → {val}")
            return "\n".join(lines)
        return f"Erreur: {r}"

    # ══════════════════════════════════════════════════════════
    # SUPABASE — 12 tables IoT
    # ══════════════════════════════════════════════════════════

    def get_recent_readings(self, device_id: str = "", sensor_type: str = "", limit: int = 20) -> str:
        """
        Dernières lectures depuis la table sensor_readings (Supabase).

        :param device_id: ID du device (ex: "Serre1-A1"). Vide = tous.
        :param sensor_type: Type : temperature, humidity, co2, lux, soil_moisture.
        :param limit: Nombre de lignes (max 100).
        :return: Tableau des lectures récentes.
        """
        limit = min(int(limit), 100)
        p = ["order=timestamp.desc", f"limit={limit}"]
        if device_id:
            p.append(f"device_id=eq.{device_id}")
        if sensor_type:
            p.append(f"sensor_type=eq.{sensor_type}")
        rows = self._sb("sensor_readings", "&".join(p))
        if isinstance(rows, list):
            if not rows:
                return "Aucune lecture trouvée."
            lines = [f"=== sensor_readings ({len(rows)} lignes) ==="]
            for r in rows:
                ts  = str(r.get("timestamp", "?"))[:19]
                dev = r.get("device_id", "?")
                st  = r.get("sensor_type", "?")
                val = r.get("value", "?")
                unit = r.get("unit", "")
                lines.append(f"  {ts} | {dev} | {st}: {val} {unit}")
            return "\n".join(lines)
        return f"Erreur Supabase: {rows}"

    def list_devices(self) -> str:
        """
        Liste tous les appareils ESP32 enregistrés dans Supabase.

        :return: Nom, serre, MAC, statut de chaque device.
        """
        rows = self._sb("devices", "order=name.asc")
        if isinstance(rows, list):
            if not rows:
                return "Aucun device enregistré."
            lines = [f"=== devices ({len(rows)}) ==="]
            for d in rows:
                lines.append(
                    f"  {d.get('name','?')} | serre: {d.get('greenhouse_id','?')} "
                    f"| statut: {d.get('status','?')} | MAC: {d.get('mac_address','?')}"
                )
            return "\n".join(lines)
        return f"Erreur: {rows}"

    def get_active_alerts(self) -> str:
        """
        Alertes actives non résolues dans les serres.

        :return: Liste des alertes (device, type, valeur, seuil, depuis quand).
        """
        rows = self._sb("alerts_fired", "resolved_at=is.null&order=fired_at.desc&limit=50")
        if isinstance(rows, list):
            if not rows:
                return "✅ Aucune alerte active en ce moment."
            lines = [f"=== ⚠️ Alertes actives ({len(rows)}) ==="]
            for a in rows:
                dev   = a.get("device_id", "?")
                atype = a.get("alert_type", "?")
                val   = a.get("current_value", "?")
                thr   = a.get("threshold_value", "?")
                ts    = str(a.get("fired_at", "?"))[:19]
                lines.append(f"  🔴 {dev} | {atype}: {val} (seuil: {thr}) | depuis: {ts}")
            return "\n".join(lines)
        return f"Erreur: {rows}"

    def get_crop_plantings(self, greenhouse_id: str = "") -> str:
        """
        Cultures en cours dans les serres.

        :param greenhouse_id: ID serre (ex: "B1", "A1"). Vide = toutes.
        :return: Espèce, date plantation, stade de croissance.
        """
        p = "order=planting_date.desc&limit=30"
        if greenhouse_id:
            p += f"&greenhouse_id=eq.{greenhouse_id}"
        rows = self._sb("crop_plantings", p)
        if isinstance(rows, list):
            if not rows:
                return "Aucune culture trouvée."
            lines = [f"=== Cultures ({len(rows)}) ==="]
            for c in rows:
                lines.append(
                    f"  Serre {c.get('greenhouse_id','?')} | {c.get('species','?')} "
                    f"| planté: {c.get('planting_date','?')} | stade: {c.get('growth_stage','?')}"
                )
            return "\n".join(lines)
        return f"Erreur: {rows}"

    def query_table(self, table: str, filters: str = "", limit: int = 20) -> str:
        """
        Requête sur n'importe quelle table Supabase.

        :param table: Tables : sensor_readings, devices, greenhouses, alerts_fired,
                      alert_thresholds, crop_plantings, esp32_commands, action_log,
                      admin_audit_log, import_jobs, sunrise_sunset_cache,
                      _sdm07_pending_requests
        :param filters: Filtres PostgREST (ex: "status=eq.active&order=created_at.desc")
        :param limit: Max lignes (défaut 20, max 100)
        :return: Données JSON formatées.
        """
        limit = min(int(limit), 100)
        p = f"limit={limit}" + (f"&{filters}" if filters else "")
        rows = self._sb(table, p)
        if isinstance(rows, list):
            if not rows:
                return f"Table '{table}': vide."
            return f"Table '{table}' ({len(rows)} lignes):\n" + json.dumps(rows, indent=2, default=str)
        return f"Erreur: {rows}"

    # ══════════════════════════════════════════════════════════
    # GRAFANA — dashboards et alertes
    # ══════════════════════════════════════════════════════════

    def list_grafana_dashboards(self) -> str:
        """
        Liste tous les dashboards Grafana disponibles.

        :return: UID, titre et URL de chaque dashboard.
        """
        r = self._gf("/api/search?type=dash-db")
        if isinstance(r, list):
            if not r:
                return "Aucun dashboard."
            lines = ["=== Dashboards Grafana ==="]
            for d in r:
                uid   = d.get("uid", "?")
                title = d.get("title", "?")
                lines.append(f"  [{uid}] {title} → http://192.168.0.74:3001/d/{uid}")
            return "\n".join(lines)
        return f"Erreur Grafana: {r}"

    def get_grafana_alerts(self) -> str:
        """
        Alertes actives dans Grafana Alert Manager.

        :return: Nom, état et sévérité des alertes Grafana.
        """
        r = self._gf("/api/alertmanager/grafana/api/v2/alerts")
        if isinstance(r, list):
            if not r:
                return "✅ Aucune alerte Grafana active."
            lines = [f"=== Alertes Grafana ({len(r)}) ==="]
            for a in r[:20]:
                name = a.get("labels", {}).get("alertname", "?")
                state = a.get("status", {}).get("state", "?")
                lines.append(f"  [{state.upper()}] {name}")
            return "\n".join(lines)
        return f"Erreur: {r}"

    # ══════════════════════════════════════════════════════════
    # SYNTHÈSE GLOBALE
    # ══════════════════════════════════════════════════════════

    def get_global_status(self) -> str:
        """
        Rapport complet de l'état actuel des serres : alertes + températures + CO2.

        :return: Statut global formaté avec toutes les métriques clés.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [f"╔══ STATUT SERRES DE MARCEL — {now} ══╗", ""]

        # Alertes
        lines.append(self.get_active_alerts())
        lines.append("")

        # Températures
        lines.append("=== Températures actuelles ===")
        r = self._prom("esp32_temperature_celsius")
        if isinstance(r, dict) and r.get("status") == "success":
            items = sorted(r["data"].get("result", []), key=lambda x: x.get("metric", {}).get("device", ""))
            for it in items:
                dev = it.get("metric", {}).get("device", "?")
                val = it.get("value", [None, "N/A"])[1]
                lines.append(f"  {dev}: {val} °C")
        else:
            lines.append("  (Prometheus indisponible)")

        lines.append("")

        # CO2
        lines.append("=== CO2 actuels ===")
        r = self._prom("esp32_co2_ppm")
        if isinstance(r, dict) and r.get("status") == "success":
            items = sorted(r["data"].get("result", []), key=lambda x: x.get("metric", {}).get("device", ""))
            for it in items:
                dev = it.get("metric", {}).get("device", "?")
                val = it.get("value", [None, "N/A"])[1]
                lines.append(f"  {dev}: {val} ppm")
        else:
            lines.append("  (Pas de données CO2)")

        return "\n".join(lines)
