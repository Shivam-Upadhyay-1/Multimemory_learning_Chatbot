
import json
import sqlite3
import html
import webbrowser
from pathlib import Path
from datetime import datetime
from collections import Counter

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE = BASE_DIR / "long_term_memory.db"
EMBEDDING_DATABASE = BASE_DIR / "memory_embeddings.db"

HEALTH_REPORT = BASE_DIR / "memory_health_report.json"
MAINTENANCE_REPORT = BASE_DIR / "memory_maintenance_report.json"
DUPLICATE_REPORT = BASE_DIR / "memory_duplicate_verification_results.json"
CONFLICT_REPORT = BASE_DIR / "memory_conflict_resolution_results.json"

HISTORY_FILE = BASE_DIR / "memory_dashboard_history.jsonl"
OUTPUT_FILE = BASE_DIR / "memory_dashboard.html"


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def find_value(data, keys):
    if isinstance(data, dict):
        for key in keys:
            if key in data:
                return data[key]

        for value in data.values():
            result = find_value(value, keys)
            if result is not None:
                return result

    elif isinstance(data, list):
        for item in data:
            result = find_value(item, keys)
            if result is not None:
                return result

    return None


def number(value, default=0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def percentage(part, total):
    return round((part / total) * 100, 2) if total else 0


# ============================================================
# DATABASE STATISTICS
# ============================================================

def get_database_statistics():

    stats = {
        "total": 0,
        "active": 0,
        "archived": 0,
        "superseded": 0,
        "expired": 0,
        "types": {},
        "status_distribution": {},
        "evidence": 0,
        "memories_with_evidence": 0,
        "relationships": 0,
        "connected_active_memories": 0,
        "database_error": None
    }

    if not DATABASE.exists():
        stats["database_error"] = "Database not found"
        return stats

    connection = sqlite3.connect(str(DATABASE))
    connection.row_factory = sqlite3.Row

    try:
        cursor = connection.cursor()

        # All memory statuses
        cursor.execute("""
            SELECT status, COUNT(*) AS count
            FROM memories
            GROUP BY status
        """)

        for row in cursor.fetchall():
            status = row["status"]
            count = row["count"]

            stats["status_distribution"][status] = count
            stats[status] = count
            stats["total"] += count

        # Active memories only, counted distinctly per type
        cursor.execute("""
            SELECT mt.memory_type,
                   COUNT(DISTINCT mt.memory_id) AS count
            FROM memory_types mt
            JOIN memories m ON m.memory_id = mt.memory_id
            WHERE m.status = 'active'
            GROUP BY mt.memory_type
        """)

        stats["types"] = {
            row["memory_type"]: row["count"]
            for row in cursor.fetchall()
        }

        # Evidence records
        cursor.execute("""
            SELECT COUNT(*)
            FROM memory_evidence
        """)

        stats["evidence"] = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(DISTINCT e.memory_id)
            FROM memory_evidence e
            JOIN memories m ON m.memory_id = e.memory_id
            WHERE m.status = 'active'
        """)

        stats["memories_with_evidence"] = cursor.fetchone()[0]

        # Relationship records
        cursor.execute("""
            SELECT COUNT(*)
            FROM memory_relationships
        """)

        stats["relationships"] = cursor.fetchone()[0]

        # Distinct active memories connected through either endpoint
        cursor.execute("""
            SELECT COUNT(DISTINCT connected.memory_id)
            FROM (
                SELECT r.source_memory_id AS memory_id
                FROM memory_relationships r
                JOIN memories m
                    ON m.memory_id = r.source_memory_id
                WHERE m.status = 'active'

                UNION

                SELECT r.target_memory_id AS memory_id
                FROM memory_relationships r
                JOIN memories m
                    ON m.memory_id = r.target_memory_id
                WHERE m.status = 'active'
            ) AS connected
        """)

        stats["connected_active_memories"] = cursor.fetchone()[0]

    except sqlite3.Error as error:
        stats["database_error"] = str(error)

    finally:
        connection.close()

    return stats


# ============================================================
# RETRIEVAL INDEX
# ============================================================

def get_retrieval_statistics():

    result = {
        "indexed": 0,
        "available": False
    }

    if not EMBEDDING_DATABASE.exists():
        return result

    try:
        connection = sqlite3.connect(str(EMBEDDING_DATABASE))
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type='table' AND name='embeddings'
        """)

        if cursor.fetchone():
            cursor.execute("SELECT COUNT(*) FROM embeddings")
            result["indexed"] = cursor.fetchone()[0]
            result["available"] = True

        connection.close()

    except sqlite3.Error:
        pass

    return result


# ============================================================
# REPORT STATISTICS
# ============================================================

def get_report_statistics():

    health = load_json(HEALTH_REPORT)
    maintenance = load_json(MAINTENANCE_REPORT)
    duplicates = load_json(DUPLICATE_REPORT)
    conflicts = load_json(CONFLICT_REPORT)

    score = find_value(
        health,
        ["health_score", "overall_score", "score"]
    )

    if isinstance(score, dict):
        score = find_value(score, ["score", "value", "overall"])

    duplicate_data = find_value(
        duplicates,
        ["verified_duplicates", "duplicate_count"]
    )

    if isinstance(duplicate_data, list):
        duplicate_count = len(duplicate_data)
    else:
        duplicate_count = number(duplicate_data)

    conflict_data = find_value(
        conflicts,
        ["conflicts", "conflict_count"]
    )

    if isinstance(conflict_data, list):
        conflict_count = len(conflict_data)
    else:
        conflict_count = number(conflict_data)

    modules = find_value(
        maintenance,
        ["modules", "module_results", "results"]
    )

    return {
        "health_score": number(score),
        "health_available": bool(health),
        "duplicates": int(duplicate_count),
        "conflicts": int(conflict_count),
        "modules": modules if isinstance(modules, (dict, list)) else {}
    }


# ============================================================
# HISTORICAL SNAPSHOTS
# ============================================================

def load_history():

    history = []

    if not HISTORY_FILE.exists():
        return history

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            for line in file:
                try:
                    item = json.loads(line)

                    if "timestamp" in item:
                        history.append(item)

                except json.JSONDecodeError:
                    continue

    except OSError:
        pass

    return history[-100:]


def save_snapshot(database, reports):

    snapshot = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": database["total"],
        "active": database["active"],
        "archived": database["archived"],
        "health_score": (
            reports["health_score"]
            if reports["health_available"]
            else None
        )
    }

    with open(HISTORY_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(snapshot) + "\n")


# ============================================================
# MAINTENANCE TABLE
# ============================================================

def build_maintenance_table(modules):

    rows = ""

    if isinstance(modules, dict):
        entries = modules.items()

    elif isinstance(modules, list):
        entries = [
            (
                item.get("name", item.get("module", "Module")),
                item
            )
            if isinstance(item, dict)
            else (str(item), {})
            for item in modules
        ]

    else:
        entries = []

    for name, result in entries:

        if isinstance(result, dict):
            status = result.get(
                "status",
                result.get("success", "Unknown")
            )
        else:
            status = result

        rows += f"""
        <tr>
            <td>{html.escape(str(name))}</td>
            <td>{html.escape(str(status))}</td>
        </tr>
        """

    if not rows:
        rows = """
        <tr>
            <td colspan="2">No maintenance report available</td>
        </tr>
        """

    return rows


# ============================================================
# DASHBOARD GENERATOR
# ============================================================

def generate_dashboard():

    database = get_database_statistics()
    retrieval = get_retrieval_statistics()
    reports = get_report_statistics()

    save_snapshot(database, reports)
    history = load_history()

    total = database["total"]
    active = database["active"]

    index_coverage = (
        percentage(retrieval["indexed"], active)
        if retrieval["available"]
        else 0
    )

    evidence_coverage = percentage(
        database["memories_with_evidence"],
        active
    )

    relationship_coverage = percentage(
        database["connected_active_memories"],
        active
    )

    # Active memory type counts
    type_labels = list(database["types"].keys())
    type_values = list(database["types"].values())

    # Status counts
    status_labels = list(database["status_distribution"].keys())
    status_values = list(database["status_distribution"].values())

    # Historical trends
    timestamps = [
        item["timestamp"].replace("T", " ")
        for item in history
    ]

    total_history = [item.get("total", 0) for item in history]
    active_history = [item.get("active", 0) for item in history]

    health_history = [
        item.get("health_score")
        for item in history
    ]

    chart_data = {
        "typeLabels": type_labels,
        "typeValues": type_values,
        "statusLabels": status_labels,
        "statusValues": status_values,
        "timestamps": timestamps,
        "totalHistory": total_history,
        "activeHistory": active_history,
        "healthHistory": health_history
    }

    chart_json = json.dumps(chart_data).replace("<", "\\u003c")

    score = reports["health_score"]

    if not reports["health_available"]:
        health_status = "No report"
    elif score >= 85:
        health_status = "Healthy"
    elif score >= 70:
        health_status = "Moderate"
    elif score >= 50:
        health_status = "Needs Attention"
    else:
        health_status = "Critical"

    generated = datetime.now().strftime("%d %B %Y, %I:%M:%S %p")

    maintenance_rows = build_maintenance_table(reports["modules"])

    # ========================================================
    # HTML
    # ========================================================

    page = f"""
<!DOCTYPE html>
<html lang="en">
<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Cognitive Memory Dashboard V2</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #0b1120;
    color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}

header {{
    background: #111b2e;
    border-bottom: 1px solid #26364f;
    padding: 28px 5%;
}}

header h1 {{
    margin: 0;
    font-size: 27px;
}}

header p {{
    color: #94a3b8;
}}

.container {{
    max-width: 1500px;
    margin: auto;
    padding: 25px 5%;
}}

.section-title {{
    margin: 35px 0 18px;
    font-size: 19px;
}}

.grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 17px;
}}

.card, .chart-card, .table-card {{
    background: #151f32;
    border: 1px solid #26364f;
    border-radius: 13px;
    padding: 22px;
}}

.card h3 {{
    color: #94a3b8;
    font-size: 13px;
    font-weight: 500;
    margin: 0 0 14px;
}}

.metric {{
    font-size: 31px;
    font-weight: 700;
}}

.green {{
    color: #34d399;
}}

.blue {{
    color: #38bdf8;
}}

.muted {{
    color: #94a3b8;
}}

.subtext {{
    font-size: 12px;
    color: #94a3b8;
    margin-top: 9px;
}}

.progress {{
    height: 8px;
    background: #29364a;
    border-radius: 10px;
    margin-top: 13px;
    overflow: hidden;
}}

.progress-bar {{
    height: 100%;
    background: #38bdf8;
}}

.chart-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 18px;
}}

.chart-card h3 {{
    font-size: 15px;
    margin-top: 0;
}}

.chart-container {{
    height: 270px;
    position: relative;
}}

.table-card {{
    overflow-x: auto;
}}

table {{
    width: 100%;
    border-collapse: collapse;
}}

th, td {{
    padding: 14px;
    text-align: left;
    border-bottom: 1px solid #29364a;
    font-size: 13px;
}}

th {{
    color: #94a3b8;
}}

footer {{
    text-align: center;
    padding: 30px;
    color: #64748b;
    font-size: 12px;
}}

button {{
    background: #1e3a5f;
    color: white;
    border: 1px solid #365779;
    padding: 10px 17px;
    border-radius: 8px;
    cursor: pointer;
}}

button:hover {{
    background: #28517e;
}}

@media(max-width: 600px) {{
    .container {{
        padding: 20px 4%;
    }}

    .metric {{
        font-size: 26px;
    }}
}}

</style>
</head>

<body>

<header>
    <h1>Bio-Inspired Cognitive AI</h1>
    <p>Long-Term Memory and Continual Learning | Dashboard V2</p>
    <button onclick="location.reload()">Refresh Dashboard</button>
</header>

<div class="container">

<h2 class="section-title">System Overview</h2>

<div class="grid">

    <div class="card">
        <h3>Total Memories</h3>
        <div class="metric">{total}</div>
        <div class="subtext">All stored records</div>
    </div>

    <div class="card">
        <h3>Active Memories</h3>
        <div class="metric green">{active}</div>
        <div class="subtext">Currently available records</div>
    </div>

    <div class="card">
        <h3>Archived Memories</h3>
        <div class="metric">{database["archived"]}</div>
        <div class="subtext">Archived records</div>
    </div>

    <div class="card">
        <h3>Superseded Memories</h3>
        <div class="metric">{database["superseded"]}</div>
        <div class="subtext">Replaced or superseded records</div>
    </div>

    <div class="card">
        <h3>Health Score</h3>
        <div class="metric green">
            {"%.2f" % score if reports["health_available"] else "N/A"}
        </div>
        <div class="subtext">{health_status} — custom prototype metric</div>
    </div>

</div>


<h2 class="section-title">Memory System Performance</h2>

<div class="grid">

    <div class="card">
        <h3>Retrieval Index Coverage</h3>
        <div class="metric blue">{index_coverage:.1f}%</div>
        <div class="progress">
            <div class="progress-bar" style="width:{min(index_coverage, 100)}%"></div>
        </div>
        <div class="subtext">
            {retrieval["indexed"]} indexed / {active} active
        </div>
    </div>

    <div class="card">
        <h3>Evidence Coverage</h3>
        <div class="metric blue">{evidence_coverage:.1f}%</div>
        <div class="progress">
            <div class="progress-bar" style="width:{min(evidence_coverage, 100)}%"></div>
        </div>
        <div class="subtext">
            {database["memories_with_evidence"]} active memories with evidence
        </div>
    </div>

    <div class="card">
        <h3>Relationship Coverage</h3>
        <div class="metric blue">{relationship_coverage:.1f}%</div>
        <div class="progress">
            <div class="progress-bar" style="width:{min(relationship_coverage, 100)}%"></div>
        </div>
        <div class="subtext">
            {database["connected_active_memories"]} connected active memories
        </div>
    </div>

    <div class="card">
        <h3>Stored Relationships</h3>
        <div class="metric">{database["relationships"]}</div>
        <div class="subtext">Relationship records</div>
    </div>

</div>


<h2 class="section-title">Memory Analytics</h2>

<div class="chart-grid">

    <div class="chart-card">
        <h3>Active Memory Type Distribution</h3>
        <div class="chart-container">
            <canvas id="typeChart"></canvas>
        </div>
        <p class="subtext">
            Multi-label counts: one memory can belong to multiple types.
        </p>
    </div>

    <div class="chart-card">
        <h3>Memory Status Distribution</h3>
        <div class="chart-container">
            <canvas id="statusChart"></canvas>
        </div>
    </div>

</div>


<h2 class="section-title">Continual Learning Trends</h2>

<div class="chart-grid">

    <div class="chart-card">
        <h3>Memory Growth History</h3>
        <div class="chart-container">
            <canvas id="growthChart"></canvas>
        </div>
    </div>

    <div class="chart-card">
        <h3>Health Score History</h3>
        <div class="chart-container">
            <canvas id="healthChart"></canvas>
        </div>
    </div>

</div>


<h2 class="section-title">Maintenance and Quality Monitoring</h2>

<div class="grid">

    <div class="card">
        <h3>Verified Duplicate Groups</h3>
        <div class="metric">{reports["duplicates"]}</div>
        <div class="subtext">Latest verification report</div>
    </div>

    <div class="card">
        <h3>Detected Conflicts</h3>
        <div class="metric">{reports["conflicts"]}</div>
        <div class="subtext">Latest conflict report</div>
    </div>

    <div class="card">
        <h3>Evidence Records</h3>
        <div class="metric">{database["evidence"]}</div>
        <div class="subtext">All stored evidence records</div>
    </div>

    <div class="card">
        <h3>Embedding Index</h3>
        <div class="metric">
            {"Available" if retrieval["available"] else "Unavailable"}
        </div>
        <div class="subtext">SQLite embedding cache</div>
    </div>

</div>


<h2 class="section-title">Active Memory Type Distribution</h2>

<div class="table-card">
<table>
<thead>
<tr>
    <th>Memory Type</th>
    <th>Active Memory Count</th>
</tr>
</thead>
<tbody>
"""

    for memory_type, count in database["types"].items():
        page += f"""
        <tr>
            <td>{html.escape(str(memory_type).title())}</td>
            <td>{count}</td>
        </tr>
        """

    if not database["types"]:
        page += """
        <tr><td colspan="2">No active memory types found</td></tr>
        """

    page += f"""
</tbody>
</table>
</div>


<h2 class="section-title">Maintenance Module Status</h2>

<div class="table-card">
<table>
<thead>
<tr>
    <th>Module</th>
    <th>Status</th>
</tr>
</thead>
<tbody>
{maintenance_rows}
</tbody>
</table>
</div>

<footer>
    Generated: {generated}<br>
    Bio-Inspired Cognitive AI Research Prototype<br>
    Read-only dashboard — no memory records modified.
</footer>

</div>


<script>

const data = {chart_json};

Chart.defaults.color = "#94a3b8";
Chart.defaults.borderColor = "#29364a";

const commonOptions = {{
    responsive: true,
    maintainAspectRatio: false
}};

new Chart(document.getElementById("typeChart"), {{
    type: "bar",
    data: {{
        labels: data.typeLabels,
        datasets: [{{
            label: "Active memories",
            data: data.typeValues,
            backgroundColor: "#38bdf8",
            borderRadius: 6
        }}]
    }},
    options: {{
        ...commonOptions,
        scales: {{
            y: {{
                beginAtZero: true,
                ticks: {{ precision: 0 }}
            }}
        }}
    }}
}});

new Chart(document.getElementById("statusChart"), {{
    type: "bar",
    data: {{
        labels: data.statusLabels,
        datasets: [{{
            label: "Memory records",
            data: data.statusValues,
            backgroundColor: "#a78bfa",
            borderRadius: 6
        }}]
    }},
    options: {{
        ...commonOptions,
        scales: {{
            y: {{
                beginAtZero: true,
                ticks: {{ precision: 0 }}
            }}
        }}
    }}
}});

new Chart(document.getElementById("growthChart"), {{
    type: "line",
    data: {{
        labels: data.timestamps,
        datasets: [
            {{
                label: "Total memories",
                data: data.totalHistory,
                borderColor: "#38bdf8",
                tension: 0.3
            }},
            {{
                label: "Active memories",
                data: data.activeHistory,
                borderColor: "#34d399",
                tension: 0.3
            }}
        ]
    }},
    options: commonOptions
}});

new Chart(document.getElementById("healthChart"), {{
    type: "line",
    data: {{
        labels: data.timestamps,
        datasets: [{{
            label: "Health score",
            data: data.healthHistory,
            borderColor: "#a78bfa",
            backgroundColor: "rgba(167,139,250,0.12)",
            fill: true,
            tension: 0.3,
            spanGaps: true
        }}]
    }},
    options: {{
        ...commonOptions,
        scales: {{
            y: {{
                min: 0,
                max: 100
            }}
        }}
    }}
}});

</script>

</body>
</html>
"""

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write(page)

    print("\n" + "=" * 55)
    print("COGNITIVE MEMORY DASHBOARD V2")
    print("=" * 55)
    print(f"Total memories:          {total}")
    print(f"Active memories:         {active}")
    print(f"Archived memories:       {database['archived']}")
    print(f"Superseded memories:     {database['superseded']}")
    print(f"Retrieval coverage:      {index_coverage:.2f}%")
    print(f"Evidence coverage:       {evidence_coverage:.2f}%")
    print(f"Relationship coverage:   {relationship_coverage:.2f}%")
    print(f"Health score:            {score:.2f}/100" if reports["health_available"] else "Health score: N/A")
    print("=" * 55)
    print(f"Dashboard: {OUTPUT_FILE}")
    print("READ-ONLY MODE")
    print("=" * 55)

    webbrowser.open(OUTPUT_FILE.resolve().as_uri())


if __name__ == "__main__":
    generate_dashboard()
