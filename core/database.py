"""
Database connection layer.
Fully backed by PostgreSQL for high reliability, zero data corruption,
and ACID compliance across all backend routes and services.
"""
import os
from core.postgres_db import (
    init_pg_pool,
    PGAttendanceCollection,
    PGGroupsCollection,
    PGEmployeesCollection,
    PGUsersCollection,
    PGRecipientsCollection,
    PGHolidaysCollection
)

# Threshold for face recognition match score
RECOGNITION_THRESHOLD = 0.60

# Initialize PostgreSQL Connection Pool
init_pg_pool()

attendance_col = PGAttendanceCollection()
groups_col = PGGroupsCollection()
registered_faces_col = PGEmployeesCollection()
employees_col = registered_faces_col
users_col = PGUsersCollection()
recipients_col = PGRecipientsCollection()
holidays_col = PGHolidaysCollection()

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
        }

    def __getitem__(self, name):
        return self._collections.get(name)

db = PGDatabaseWrapper()

print("[OK] PostgreSQL Database Adapter Loaded Successfully.")
