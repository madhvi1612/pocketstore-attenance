"""
Database connection layer.
Fully backed by PostgreSQL as the single database for high reliability,
zero data corruption, and ACID compliance across all backend routes and services.
"""
from core.postgres_db import (
    init_pg_pool,
    is_pg_ready,
    PGAttendanceCollection,
    PGGroupsCollection,
    PGEmployeesCollection,
    PGUsersCollection,
    PGRecipientsCollection,
    PGHolidaysCollection,
    PGAuditLogsCollection,
    get_device_branch,
    get_device_for_branch,
    set_device_branch,
    resolve_device_identity,
    register_or_update_device,
    list_devices,
    set_device_status,
    delete_device,
    normalize_imei,
    validate_imei,
    log_audit_event,
)

# Threshold for face recognition match score
RECOGNITION_THRESHOLD = 0.45

# Initialize PostgreSQL Connection
init_pg_pool()

attendance_col = PGAttendanceCollection()
groups_col = PGGroupsCollection()
registered_faces_col = PGEmployeesCollection()
employees_col = registered_faces_col
users_col = PGUsersCollection()
recipients_col = PGRecipientsCollection()
holidays_col = PGHolidaysCollection()
audit_logs_col = PGAuditLogsCollection()


class PGDatabaseWrapper:
    """PostgreSQL Database Wrapper supporting dict-style collection access."""
    def __init__(self):
        self._collections = {
            "Attendance": attendance_col,
            "Groups": groups_col,
            "RegisteredFaces": registered_faces_col,
            "Employees": employees_col,
            "Users": users_col,
            "Recipients": recipients_col,
            "Holidays": holidays_col,
            "AuditLogs": audit_logs_col,
        }

    def __getitem__(self, name):
        return self._collections.get(name)


db = PGDatabaseWrapper()

print("[OK] PostgreSQL Database Adapter Loaded Successfully.")
