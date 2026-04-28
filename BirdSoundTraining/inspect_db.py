import sqlite3
import struct

conn = sqlite3.connect('embeddings.db')
c = conn.cursor()

# Tables
c.execute("SELECT name FROM sqlite_master WHERE type='table'")
print('Tables:', c.fetchall())

# Schema
c.execute("PRAGMA table_info(bird_embeddings)")
print('Schema:', c.fetchall())

# Count
c.execute('SELECT COUNT(*) FROM bird_embeddings')
print('Total rows:', c.fetchone()[0])

# Distinct ebird codes
c.execute('SELECT COUNT(DISTINCT ebird_code) FROM bird_embeddings')
print('Distinct ebird_codes:', c.fetchone()[0])

# Sample rows
c.execute('SELECT id, filename, ebird_code, length(embedding) FROM bird_embeddings LIMIT 5')
print('\nSample rows (id, filename, ebird_code, embedding_bytes):')
for r in c.fetchall():
    print(r)

# Check embedding format - unpack first row
c.execute('SELECT embedding FROM bird_embeddings LIMIT 1')
blob = c.fetchone()[0]
num_floats = len(blob) // 4
print(f'\nEmbedding: {len(blob)} bytes = {num_floats} floats')
values = struct.unpack(f'{num_floats}f', blob)
print(f'First 10 values: {values[:10]}')
print(f'Min: {min(values):.4f}, Max: {max(values):.4f}, Mean: {sum(values)/len(values):.4f}')

# Sample ebird codes
c.execute('SELECT ebird_code, COUNT(*) as cnt FROM bird_embeddings GROUP BY ebird_code ORDER BY cnt DESC LIMIT 10')
print('\nTop 10 ebird_codes by count:')
for r in c.fetchall():
    print(f'  {r[0]}: {r[1]}')

conn.close()
