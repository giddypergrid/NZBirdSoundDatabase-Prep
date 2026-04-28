@echo off
echo Setting up bird embeddings table in django database...
echo.
mysql -u root -proot < schema.sql
if %ERRORLEVEL% EQU 0 (
    echo.
    echo Database setup completed successfully!
) else (
    echo.
    echo Database setup failed. Please check your MySQL credentials.
)
pause
