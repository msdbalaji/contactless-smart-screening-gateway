import json, time, threading
from pathlib import Path
from .config import MOCK_DB_PATH
_lock = threading.Lock()
_dbfile = Path(MOCK_DB_PATH)
if not _dbfile.exists():
    _dbfile.parent.mkdir(parents=True, exist_ok=True)
    _dbfile.write_text(json.dumps({
        "employee_db": {"EMP001":{"name":"Rajiv Singh","vaccinated":True,"last_vac_date":"2021-09-25"}},
        "detection_results": {}, "temperature_logs": {}, "sanitization_events": {}
    }, indent=2))
def _load():
    with _lock:
        return json.loads(_dbfile.read_text())
def _write(data):
    with _lock:
        _dbfile.write_text(json.dumps(data, indent=2))
def get_employee(empid):
    data = _load(); return data["employee_db"].get(empid)
def push_detection(record):
    data = _load(); key=str(int(time.time()*1000)); data["detection_results"][key]=record; _write(data); return key
def dump_all(): return _load()
