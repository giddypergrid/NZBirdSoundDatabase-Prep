"""
Safe incremental loader: ALTER bird_naming_map to add description columns,
then UPDATE rows from bird_descriptions.csv — without touching bird_audio.

Usage:
  python load_descriptions.py --password root
"""
import argparse
import csv
import os
import sys

import mysql.connector


ALTER_SQL = [
    "ALTER TABLE bird_naming_map ADD COLUMN IF NOT EXISTS description TEXT",
    "ALTER TABLE bird_naming_map ADD COLUMN IF NOT EXISTS sound_description TEXT",
    "ALTER TABLE bird_naming_map ADD COLUMN IF NOT EXISTS naughty_description VARCHAR(255)",
]

# Fallback for MySQL versions without IF NOT EXISTS on ADD COLUMN
ALTER_SQL_FALLBACK = [
    ("description", "ALTER TABLE bird_naming_map ADD COLUMN description TEXT"),
    ("sound_description", "ALTER TABLE bird_naming_map ADD COLUMN sound_description TEXT"),
    ("naughty_description", "ALTER TABLE bird_naming_map ADD COLUMN naughty_description VARCHAR(255)"),
]

UPDATE_SQL = (
    "UPDATE bird_naming_map SET description=%s, sound_description=%s, "
    "naughty_description=%s WHERE eBird=%s"
)


def column_exists(cursor, table: str, col: str) -> bool:
    cursor.execute(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = DATABASE() AND table_name = %s AND column_name = %s",
        (table, col),
    )
    return cursor.fetchone() is not None


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptions",
                        default=os.path.join(script_dir, "bird_descriptions.csv"))
    parser.add_argument("--host", default=os.getenv("MYSQL_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MYSQL_PORT", "3306")))
    parser.add_argument("--user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--password", default=os.getenv("MYSQL_PASS", ""))
    parser.add_argument("--database", default=os.getenv("MYSQL_DB", "django"))
    args = parser.parse_args()

    if not os.path.isfile(args.descriptions):
        print(f"ERROR: descriptions file not found: {args.descriptions}")
        sys.exit(1)

    conn = mysql.connector.connect(
        host=args.host, port=args.port, user=args.user,
        password=args.password, database=args.database,
    )
    cursor = conn.cursor()

    # Ensure columns exist (portable across MySQL versions)
    for col, sql in ALTER_SQL_FALLBACK:
        if not column_exists(cursor, "bird_naming_map", col):
            print(f"Adding column `{col}` ...")
            cursor.execute(sql)
        else:
            print(f"Column `{col}` already exists.")
    conn.commit()

    # Load and merge
    updated = 0
    missing = []
    with open(args.descriptions, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute(UPDATE_SQL, (
                row["description"],
                row["sound_description"],
                row["naughty_description"],
                row["eBird"],
            ))
            if cursor.rowcount > 0:
                updated += 1
            else:
                missing.append(row["eBird"])
    conn.commit()

    print(f"\nUpdated {updated} rows with descriptions.")
    if missing:
        print(f"No bird_naming_map row found for {len(missing)} eBird codes: {missing}")

    cursor.close()
    conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
