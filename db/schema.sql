-- A deliberately small company database with exactly enough structure that
-- answering a realistic question requires a JOIN and a look at the schema
-- first. Three tables, two foreign keys, one nullable lead.

CREATE TABLE departments (
    id       INTEGER PRIMARY KEY,
    name     TEXT    NOT NULL UNIQUE,
    location TEXT    NOT NULL,
    budget   INTEGER NOT NULL
);

CREATE TABLE employees (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    role          TEXT    NOT NULL,
    salary        INTEGER NOT NULL,
    hired_on      TEXT    NOT NULL
);

CREATE TABLE projects (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id),
    lead_id       INTEGER          REFERENCES employees(id),
    cost          INTEGER NOT NULL,
    status        TEXT    NOT NULL CHECK (status IN ('active', 'paused', 'done'))
);

CREATE INDEX idx_employees_department ON employees(department_id);
CREATE INDEX idx_projects_department  ON projects(department_id);
