/**
 * Prisma ORM Staff Synchronization Service
 *
 * Reads normalized staff records (JSON array) from stdin or exported function,
 * maps external Staff API fields to the existing `employees` table inside a
 * single Prisma transaction, and preserves existing `avg_embedding` data.
 *
 * Mapping:
 *   API id           -> employees.ecn_code (String)
 *   API emp_id       -> employees.emp_id (Int | null)
 *   API name         -> employees.name (String)
 *   API branch       -> employees.branch (String)
 *   API joining_date -> employees.registration_date (String | null)
 *   API leaving_date -> employees.leave_date (String | null)
 *   API is_delete    -> employees.is_active (false -> 1, true -> 0)
 */

const path = require("path");
require("dotenv").config({ path: path.resolve(__dirname, "..", ".env") });
const { PrismaClient } = require("@prisma/client");

function parseIsActive(isDeleteVal) {
  if (typeof isDeleteVal === "boolean") {
    return isDeleteVal ? 0 : 1;
  }
  if (typeof isDeleteVal === "number") {
    return Number(isDeleteVal) === 1 ? 0 : 1;
  }
  const s = String(isDeleteVal || "").trim().toLowerCase();
  if (s === "true" || s === "1" || s === "yes" || s === "deleted") {
    return 0;
  }
  return 1;
}

function toNullableInt(val) {
  if (val === null || val === undefined || String(val).trim() === "") {
    return null;
  }
  const parsed = Number.parseInt(String(val).trim(), 10);
  return Number.isNaN(parsed) ? null : parsed;
}

async function syncStaffWithPrisma(rawStaff, prismaClient) {
  const ownsClient = !prismaClient;
  const prisma = prismaClient || new PrismaClient();

  if (!Array.isArray(rawStaff) || rawStaff.length === 0) {
    if (ownsClient) await prisma.$disconnect();
    return {
      success: true,
      stats: { total: 0, created: 0, updated: 0, deactivated: 0, reactivated: 0, skipped: 0 },
      records: [],
    };
  }

  try {
    const result = await prisma.$transaction(
      async (tx) => {
        const stats = {
          total: rawStaff.length,
          created: 0,
          updated: 0,
          deactivated: 0,
          reactivated: 0,
          skipped: 0,
        };
        const syncedRecords = [];

        for (const item of rawStaff) {
          if (!item || typeof item !== "object") {
            stats.skipped += 1;
            continue;
          }

          const extIdRaw = item.id !== undefined && item.id !== null ? item.id : item.staff_id;
          const ecnCode = extIdRaw !== undefined && extIdRaw !== null ? String(extIdRaw).trim() : "";
          if (!ecnCode) {
            stats.skipped += 1;
            continue;
          }

          const empId = toNullableInt(item.emp_id);
          const empName = String(item.name || "").trim() || `Employee ${ecnCode}`;
          const branch = item.branch !== null && item.branch !== undefined ? String(item.branch).trim() : "";
          const registrationDate =
            item.joining_date !== null && item.joining_date !== undefined && String(item.joining_date).trim() !== ""
              ? String(item.joining_date).trim()
              : null;
          const leaveDate =
            item.leaving_date !== null && item.leaving_date !== undefined && String(item.leaving_date).trim() !== ""
              ? String(item.leaving_date).trim()
              : null;
          const isActive = parseIsActive(item.is_delete);

          // Lookup strictly by external reference ecn_code (= API id)
          const existing = await tx.employees.findFirst({
            where: { ecn_code: ecnCode },
            select: {
              id: true,
              name: true,
              ecn_code: true,
              emp_id: true,
              branch: true,
              school_college: true,
              registration_date: true,
              leave_date: true,
              is_active: true,
            },
          });

          if (existing) {
            const prevActive = existing.is_active === null || existing.is_active === undefined ? 1 : Number(existing.is_active);
            const nextSchool = branch || existing.school_college || "";
            const nextBranch = branch || existing.branch || "";

            // Update details & is_active while NEVER overwriting avg_embedding
            const updatedRow = await tx.employees.update({
              where: { id: existing.id },
              data: {
                ecn_code: ecnCode,
                emp_id: empId !== null ? empId : existing.emp_id,
                name: empName || existing.name,
                branch: nextBranch,
                school_college: nextSchool,
                registration_date: registrationDate !== null ? registrationDate : existing.registration_date,
                leave_date: leaveDate,
                is_active: isActive,
                updated_at: new Date(),
              },
              select: {
                id: true,
                ecn_code: true,
                emp_id: true,
                name: true,
                branch: true,
                registration_date: true,
                leave_date: true,
                is_active: true,
              },
            });

            stats.updated += 1;
            if (prevActive !== isActive) {
              if (isActive === 0) stats.deactivated += 1;
              else stats.reactivated += 1;
            }
            syncedRecords.push(updatedRow);
          } else {
            // Create new employee record without face embedding
            const createdRow = await tx.employees.create({
              data: {
                ecn_code: ecnCode,
                emp_id: empId,
                name: empName,
                branch,
                school_college: branch,
                registration_date: registrationDate,
                leave_date: leaveDate,
                is_active: isActive,
                avg_embedding: null,
                updated_at: new Date(),
              },
              select: {
                id: true,
                ecn_code: true,
                emp_id: true,
                name: true,
                branch: true,
                registration_date: true,
                leave_date: true,
                is_active: true,
              },
            });

            stats.created += 1;
            if (isActive === 0) stats.deactivated += 1;
            syncedRecords.push(createdRow);
          }
        }

        return { stats, records: syncedRecords };
      },
      { maxWait: 10000, timeout: 60000 }
    );

    return { success: true, ...result };
  } finally {
    if (ownsClient) {
      await prisma.$disconnect();
    }
  }
}

async function main() {
  let raw = "";
  for await (const chunk of process.stdin) {
    raw += chunk;
  }
  const input = raw.trim() ? JSON.parse(raw) : [];
  const records = Array.isArray(input) ? input : Array.isArray(input.data) ? input.data : [];
  const out = await syncStaffWithPrisma(records);
  process.stdout.write(JSON.stringify(out));
}

if (require.main === module) {
  main().catch((err) => {
    process.stderr.write(String(err && err.stack ? err.stack : err) + "\n");
    process.stdout.write(JSON.stringify({ success: false, error: String(err && err.message ? err.message : err) }));
    process.exit(1);
  });
}

module.exports = { syncStaffWithPrisma, parseIsActive, toNullableInt };
