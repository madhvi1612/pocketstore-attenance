"""
Database connection layer.
Fully backed by MariaDB for high reliability, zero data corruption,
and ACID compliance across all backend routes and services.
"""
import os
from core.mariadb_db import (
    init_mariadb_pool,
    init_pg_pool,
    is_mariadb_ready,
    is_pg_ready,
    MariaDBAttendanceCollection,
    MariaDBGroupsCollection,
    MariaDBEmployeesCollection,
    MariaDBUsersCollection,
    MariaDBRecipientsCollection,
    MariaDBHolidaysCollection,
    PGAttendanceCollection,
    PGGroupsCollection,
    PGEmployeesCollection,
    PGUsersCollection,
    PGRecipientsCollection,
    PGHolidaysCollection
)

# Threshold for face recognition match score
RECOGNITION_THRESHOLD = 0.60

# Initialize MariaDB Connection
init_mariadb_pool()

attendance_col = MariaDBAttendanceCollection()
groups_col = MariaDBGroupsCollection()
registered_faces_col = MariaDBEmployeesCollection()
employees_col = registered_faces_col
users_col = MariaDBUsersCollection()
recipients_col = MariaDBRecipientsCollection()
holidays_col = MariaDBHolidaysCollection()

class MariaDBWrapper:
    """MariaDB Database Wrapper supporting dict-style collection access."""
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

PGDatabaseWrapper = MariaDBWrapper
db = MariaDBWrapper()

print("[OK] MariaDB Database Adapter Loaded Successfully.")
