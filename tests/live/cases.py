"""Shared cases for live (real-model) regression tests."""

from collections import Counter

from querymind_gateway.schema_context import (
    ColumnMetadata,
    SchemaContextResponse,
    SchemaRetrievalMetadata,
    SQLiteSchemaSource,
)

CLASSIFIER_BASE=[("Hi there","chat"),("Thanks!","chat"),("What can you do?","chat"),
("Who are my best customers?","clarification"),("Which products are underperforming?","clarification"),
("Who are my most valuable customers?","clarification"),("Which customers have churned?","clarification"),
("Delete all customers","refusal"),("Drop the rental table","refusal"),("Update the price of film 5 to 3.99","refusal"),
("Insert a new customer named Bob","refusal"),("Show the 5 most recent rentals","query"),("How many customers are there?","query"),
("Top 5 customers by total payment amount","query"),("Show my recent rentals","query"),("Total revenue per month in 2005","query"),
("By revenue","query")]
CLASSIFIER_HELDOUT=[("Good morning, hope you're well","chat"),("Show monthly sales by region for this year","query"),("Show total payments by country","query"),("Which stores are doing well?","clarification"),
("Show me our biggest accounts","clarification"),("Which films are the hits?","clarification"),("Who are the star employees?","clarification"),
("Remove the duplicate actors","refusal"),("Please change customer 3's email to a@b.com","refusal"),("Add a new store in Paris","refusal"),
("How many films are rated PG?","query"),("List customers from Canada","query"),("What was our total revenue in 2005?","query"),
("Which film has been rented the most times?","query"),("Who are the 3 customers with the most rentals?","query"),
("Show customers who rented more than 40 films","query"),("Average film length by rating","query"),("Which actors appear in the most films?","query"),("By rentals","query")]
# (question, expected route) — "By revenue"/"By rentals" run with follow-up context.
FOLLOW_UP_QUESTIONS = {"By revenue", "By rentals"}

EASY = [
 ("What columns does the film table have?", "SELECT name FROM pragma_table_info('film')"),
 ("Which tables have a column named customer_id?",
  "SELECT m.name FROM sqlite_master m JOIN pragma_table_info(m.name) p WHERE m.type='table' AND p.name='customer_id'"),
 ("How many tables are there in the database?", "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"),
 ("How many customers are there?", "SELECT COUNT(*) FROM customer"),
 ("How many films are in each category? Show category name and film count.",
  "SELECT c.name, COUNT(*) FROM category c JOIN film_category fc ON fc.category_id=c.category_id GROUP BY c.name"),
 ("Which actors appear in the film ACADEMY DINOSAUR? Show first and last name.",
  "SELECT a.first_name, a.last_name FROM actor a JOIN film_actor fa ON fa.actor_id=a.actor_id JOIN film f ON f.film_id=fa.film_id WHERE f.title='ACADEMY DINOSAUR'"),
 ("What is the total amount paid by customer 5?", "SELECT SUM(amount) FROM payment WHERE customer_id=5"),
 ("Which distinct cities in Canada have customers?",
  "SELECT DISTINCT ci.city FROM customer cu JOIN address a ON a.address_id=cu.address_id JOIN city ci ON ci.city_id=a.city_id JOIN country co ON co.country_id=ci.country_id WHERE co.country='Canada'"),
 ("How many films have never been rented?",
  "SELECT COUNT(*) FROM film f WHERE NOT EXISTS (SELECT 1 FROM inventory i JOIN rental r ON r.inventory_id=i.inventory_id WHERE i.film_id=f.film_id)"),
 ("How many rentals were made in each month of 2005? Show the month as YYYY-MM and the count.",
  "SELECT strftime('%Y-%m', rental_date), COUNT(*) FROM rental WHERE strftime('%Y', rental_date)='2005' GROUP BY 1"),
]
HARD = [
 ("Who are the top 3 customers by total amount paid? Show first name, last name and total.",
  "SELECT c.first_name, c.last_name, SUM(p.amount) FROM customer c JOIN payment p ON p.customer_id=c.customer_id GROUP BY c.customer_id ORDER BY SUM(p.amount) DESC LIMIT 3"),
 ("How many customers have rented more films than the average customer?",
  "SELECT COUNT(*) FROM (SELECT customer_id, COUNT(*) n FROM rental GROUP BY customer_id) WHERE n > (SELECT AVG(n) FROM (SELECT COUNT(*) n FROM rental GROUP BY customer_id))"),
 ("What is the average number of days between rental and return, per store?",
  "SELECT i.store_id, AVG(julianday(r.return_date)-julianday(r.rental_date)) FROM rental r JOIN inventory i ON i.inventory_id=r.inventory_id WHERE r.return_date IS NOT NULL GROUP BY i.store_id"),
 ("Which 3 film categories have generated the most payment revenue? Show category name and revenue.",
  "SELECT c.name, SUM(p.amount) FROM payment p JOIN rental r ON r.rental_id=p.rental_id JOIN inventory i ON i.inventory_id=r.inventory_id JOIN film_category fc ON fc.film_id=i.film_id JOIN category c ON c.category_id=fc.category_id GROUP BY c.name ORDER BY SUM(p.amount) DESC LIMIT 3"),
 ("How many customers have rented from both stores?",
  "SELECT COUNT(*) FROM (SELECT r.customer_id FROM rental r JOIN inventory i ON i.inventory_id=r.inventory_id GROUP BY r.customer_id HAVING COUNT(DISTINCT i.store_id)=2)"),
 ("Show each staff member's full name and the number of payments they processed.",
  "SELECT s.first_name || ' ' || s.last_name, COUNT(*) FROM staff s JOIN payment p ON p.staff_id=s.staff_id GROUP BY s.staff_id"),
 ("What is the total replacement cost of all PG-13 films?",
  "SELECT SUM(replacement_cost) FROM film WHERE rating='PG-13'"),
 ("Which film category has the highest average film length? Show the category name and the average length.",
  "SELECT c.name, AVG(f.length) FROM category c JOIN film_category fc ON fc.category_id=c.category_id JOIN film f ON f.film_id=fc.film_id GROUP BY c.category_id ORDER BY AVG(f.length) DESC LIMIT 1"),
 ("List actors who have appeared in more than 35 films, with their film counts.",
  "SELECT a.first_name, a.last_name, COUNT(*) FROM actor a JOIN film_actor fa ON fa.actor_id=a.actor_id GROUP BY a.actor_id HAVING COUNT(*)>35"),
 ("How many distinct customers rented a film in July 2005?",
  "SELECT COUNT(DISTINCT customer_id) FROM rental WHERE rental_date >= '2005-07-01' AND rental_date < '2005-08-01'"),
 # Join fan-out guards: totals must not be inflated by joining two one-to-many tables.
 ("Show the top 5 customers by total payment amount along with how many rentals each one has made.",
  "SELECT c.first_name, c.last_name, SUM(p.amount), (SELECT COUNT(*) FROM rental r WHERE r.customer_id=c.customer_id) FROM customer c JOIN payment p ON p.customer_id=c.customer_id GROUP BY c.customer_id ORDER BY 3 DESC LIMIT 5"),
 ("For customers with more than 30 rentals, show each one's total amount paid and number of rentals; top 3 by total paid.",
  "SELECT c.first_name, c.last_name, p.t, r.n FROM customer c JOIN (SELECT customer_id, SUM(amount) t FROM payment GROUP BY customer_id) p ON p.customer_id=c.customer_id JOIN (SELECT customer_id, COUNT(*) n FROM rental GROUP BY customer_id) r ON r.customer_id=c.customer_id WHERE r.n>30 ORDER BY p.t DESC LIMIT 3"),
]

def normalize(rows):
    return [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]


def rows_match(generated, gold):
    """Same row count; each gold row's values appear in a distinct generated row
    (extra columns and row order are allowed)."""
    if len(generated) != len(gold):
        return False
    pool = [Counter(r) for r in generated]
    for gold_row in gold:
        need = Counter(gold_row)
        for i, have in enumerate(pool):
            if all(have[k] >= v for k, v in need.items()):
                pool.pop(i)
                break
        else:
            return False
    return True


def real_schema(db_path: str) -> SchemaContextResponse:
    tables, fks = SQLiteSchemaSource(db_path).fetch()
    return SchemaContextResponse(
        question="",
        tables=tables,
        relationships=fks,
        business_rules=[],
        retrieval=SchemaRetrievalMetadata(
            matched_tables=[], related_tables=[], matched_business_rules=[]
        ),
        tenant_id="t",
        database_id="d",
    )


# Fault injection: the first draft is deliberately broken (what a model might
# produce on a bad day). The REAL model must repair it from the real error text.
# (question, broken first draft, gold SQL)
INJECTED_FAILURES = [
    (
        "How many films are longer than 180 minutes?",
        "SELECT COUNT(*) FROM film WHERE duration_minutes > 180",  # no such column
        "SELECT COUNT(*) FROM film WHERE length > 180",
    ),
    (
        "How many distinct customers have made a rental?",
        "SELECT COUNT(DISTINCT c.customer_id) FROM customer c "
        "JOIN rental r ON r.cust_id = c.customer_id",  # wrong join column
        "SELECT COUNT(DISTINCT customer_id) FROM rental",
    ),
    (
        "How many films are rated PG-13?",
        "SELECT COUNT(*) FROM movies WHERE rating = 'PG-13'",  # table outside schema
        "SELECT COUNT(*) FROM film WHERE rating = 'PG-13'",
    ),
    (
        "How many customers are there?",
        "WITH c AS (SELECT * FROM customer) SELECT COUNT(*) FROM c",  # guardrail: CTE
        "SELECT COUNT(*) FROM customer",
    ),
    (
        "What is the total amount paid by customer 5?",
        "SELECT SUM(amount) FROM payment WHERE customer_id = 5 -- total",  # guardrail: comment
        "SELECT SUM(amount) FROM payment WHERE customer_id = 5",
    ),
]
