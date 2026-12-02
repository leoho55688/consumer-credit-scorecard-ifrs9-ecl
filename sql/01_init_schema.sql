-- 01_init_schema.sql
-- Indexes raw_loans on borrower_id for fast window function partitioning

CREATE INDEX idx_borrower_id ON raw_loans (borrower_id);
