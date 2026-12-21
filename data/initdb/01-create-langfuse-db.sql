-- Runs once on first postgres start. Creates the separate database Langfuse uses
-- for tracing, alongside the main `analyst` database.
CREATE DATABASE langfuse;
