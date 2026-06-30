# This project uses smolagents and requires Python 3.10+.
# Verified locally with Python 3.12.

import pandas as pd
import numpy as np
import os
import re
import time
import dotenv
import ast
import json
from pathlib import Path
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Resolve paths relative to this file so the project can run from any working directory.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Create an SQLite database in the project root.
db_engine = create_engine(f"sqlite:///{BASE_DIR / 'munder_difflin.db'}")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv(DATA_DIR / "quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv(DATA_DIR / "quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.
from smolagents import CodeAgent, OpenAIServerModel, ToolCallingAgent, tool

dotenv.load_dotenv(dotenv_path=BASE_DIR / ".env")

model = OpenAIServerModel(
    model_id="gpt-4o-mini",
    api_base="https://openai.vocareum.com/v1",
    api_key=os.getenv("UDACITY_OPENAI_API_KEY", "not-needed-for-local-tools"),
)


"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""


# Tools for inventory agent
@tool
def inventory_snapshot(as_of_date: str) -> Dict[str, int]:
    """Get all available inventory as of a date.

    Args:
        as_of_date: Date to check in YYYY-MM-DD format.

    Returns:
        Dictionary mapping each item name to its available stock count.
    """
    return get_all_inventory(as_of_date)


@tool
def item_stock_level(item_name: str, as_of_date: str) -> int:
    """Get current stock for one item as of a date.

    Args:
        item_name: Exact inventory item name.
        as_of_date: Date to check in YYYY-MM-DD format.

    Returns:
        Current stock count for the requested item.
    """
    stock_df = get_stock_level(item_name, as_of_date)
    return int(stock_df["current_stock"].iloc[0])


@tool
def supplier_delivery_date(request_date: str, quantity: int) -> str:
    """Estimate supplier delivery date for a quantity.

    Args:
        request_date: Starting date in YYYY-MM-DD format.
        quantity: Number of units needed.

    Returns:
        Estimated delivery date in YYYY-MM-DD format.
    """
    return get_supplier_delivery_date(request_date, quantity)


# Tools for quoting agent
@tool
def similar_quote_history(search_terms: str) -> str:
    """Search previous quotes using comma-separated terms.

    Args:
        search_terms: Comma-separated words from the customer request.

    Returns:
        Short text summary of similar historical quotes.
    """
    terms = [term.strip() for term in search_terms.split(",") if term.strip()]
    matches = search_quote_history(terms, limit=3)
    if not matches:
        return "No close historical quote found."
    return "; ".join(
        f"${match['total_amount']:.2f} for {match['order_size']} {match['event_type']}"
        for match in matches
    )


# Tools for ordering agent
@tool
def record_transaction(item_name: str, transaction_type: str, quantity: int, price: float, date: str) -> int:
    """Record a stock order or customer sale.

    Args:
        item_name: Exact inventory item name.
        transaction_type: Either stock_orders or sales.
        quantity: Number of units in the transaction.
        price: Total transaction price.
        date: Transaction date in YYYY-MM-DD format.

    Returns:
        Database transaction ID for the recorded row.
    """
    return create_transaction(item_name, transaction_type, quantity, price, date)


@tool
def current_cash_balance(as_of_date: str) -> float:
    """Get the cash balance as of a date.

    Args:
        as_of_date: Date to check in YYYY-MM-DD format.

    Returns:
        Cash balance as of the requested date.
    """
    return get_cash_balance(as_of_date)


@tool
def business_financial_report(as_of_date: str) -> Dict:
    """Get a financial report as of a date.

    Args:
        as_of_date: Date to check in YYYY-MM-DD format.

    Returns:
        Financial report dictionary from the starter helper.
    """
    return generate_financial_report(as_of_date)


# Set up your agents and create an orchestration agent that will manage them.

# Mermaid workflow:

# flowchart TD
# CustomerRequest[Customer request] --> Runner[PaperCompanySystem.handle_request<br/>Thin runner: build task and validate result]
# Runner --> Orchestrator[orchestrator_agent<br/>CodeAgent<br/>Delegates to managed worker agents]

# Orchestrator -->|managed agent call| Inventory[inventory_agent<br/>ToolCallingAgent<br/>Checks stock, delivery timing, and blockers]
# Inventory --> InventoryTool[inventory_decision_report<br/>Extract items/deadline<br/>Assess inventory feasibility]
# InventoryTool --> InventoryHelpers[get_all_inventory<br/>get_stock_level<br/>get_supplier_delivery_date]
# Inventory -->|RAW_RESULT| Orchestrator

# Orchestrator -->|managed agent call| Quoting[quoting_agent<br/>ToolCallingAgent<br/>Supports quote generation]
# Quoting --> QuoteTool[quote_request_report<br/>Calculate quote<br/>Use historical quote context]
# QuoteTool --> QuoteHelpers[search_quote_history]
# Quoting -->|RAW_RESULT| Orchestrator

# Orchestrator -->|if can_fulfill is true| Sales[sales_agent<br/>ToolCallingAgent<br/>Records approved transactions]
# Sales --> SalesTool[sales_activity_report<br/>Record sales/stock orders<br/>Return finance status]
# SalesTool --> SalesHelpers[create_transaction<br/>get_cash_balance<br/>generate_financial_report]
# Sales -->|RAW_RESULT| Orchestrator

# Orchestrator --> FinalResult[Final result dict<br/>fulfilled, quote_total, response, transactions_recorded]
# FinalResult --> Runner
# Runner --> CSV[test_results.csv]



ITEM_ALIASES = {item["item_name"]: [item["item_name"].lower()] for item in paper_supplies}
ITEM_ALIASES.update({
    "A4 paper": ["a4 paper", "a4 printer paper", "a4 printing paper"],
    "Letter-sized paper": ["letter-sized paper", "letter sized paper", "letter paper"],
    "Cardstock": ["cardstock", "card stock", "heavy cardstock", "white cardstock"],
    "Colored paper": ["colored paper", "assorted colored paper", "colorful paper"],
    "Glossy paper": ["glossy paper", "a4 glossy paper", "a3 glossy paper"],
    "Matte paper": ["matte paper", "a4 matte paper"],
    "Standard copy paper": ["standard copy paper", "copy paper", "printer paper"],
    "Paper napkins": ["paper napkins", "napkins"],
    "Large poster paper (24x36 inches)": ["large poster paper", "24x36"],
    "100 lb cover stock": ["100 lb cover stock", "cover stock"],
    "80 lb text paper": ["80 lb text paper", "text paper"],
})


def _unit_price(item_name: str) -> float:
    """Look up the unit price for a paper supply item.

    Args:
        item_name: Exact paper supply item name.

    Returns:
        Unit price from the starter data, or a small fallback price if missing.
    """
    for item in paper_supplies:
        if item["item_name"] == item_name:
            return float(item["unit_price"])
    return 0.10


def _extract_requested_items(request_text: str) -> List[Dict]:
    """Extract recognized paper items and quantities from customer text.

    Args:
        request_text: Customer request text to inspect.

    Returns:
        List of item dictionaries with item_name, quantity, and unit_price.
    """
    request_lower = request_text.lower()
    requested_items = []
    for item_name, aliases in ITEM_ALIASES.items():
        quantity = 0
        for alias in aliases:
            pattern = r"(\d[\d,]*)\s*(?:reams?|sheets?|boxes?|rolls?|packs?|units?|plates?|cups?|napkins?|envelopes?|cards?|flyers?)?(?:\s+of)?[^\n,.;]{0,80}" + re.escape(alias)
            matches = re.findall(pattern, request_lower)
            if matches:
                quantity += sum(int(match.replace(",", "")) for match in matches)
        if quantity == 0 and any(alias in request_lower for alias in aliases):
            quantity = 100
        if quantity > 0:
            requested_items.append(
                {
                    "item_name": item_name,
                    "quantity": quantity,
                    "unit_price": _unit_price(item_name),
                }
            )
    return requested_items


def _extract_deadline(request_text: str) -> str:
    """Extract an explicit customer deadline from the request text.

    Args:
        request_text: Customer request text that may contain a date phrase.

    Returns:
        Deadline in YYYY-MM-DD format, or an empty string if none is found.
    """
    match = re.search(r"by ([A-Z][a-z]+ \d{1,2}, \d{4})", request_text)
    if not match:
        return ""
    try:
        return datetime.strptime(match.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
    except ValueError:
        return ""


def _build_quote(items: List[Dict]) -> Dict:
    """Calculate deterministic quote totals for requested items.

    Args:
        items: List of item dictionaries with quantity and unit_price values.

    Returns:
        Quote dictionary with subtotal, total_units, discount_rate, and quote_total.
    """
    subtotal = sum(item["quantity"] * item["unit_price"] for item in items)
    total_units = sum(item["quantity"] for item in items)
    discount_rate = 0.10 if total_units >= 1000 else 0.05 if total_units >= 500 else 0.0
    quote_total = round(subtotal * (1 - discount_rate), 2)
    return {
        "subtotal": subtotal,
        "total_units": total_units,
        "discount_rate": discount_rate,
        "quote_total": quote_total,
    }


def _format_items_text(items: List[Dict]) -> str:
    """Format item dictionaries for tool-to-agent handoffs.

    Args:
        items: List of item dictionaries with item_name and quantity values.

    Returns:
        Semicolon-separated text formatted as item_name|quantity records.
    """
    return "; ".join(f"{item['item_name']}|{item['quantity']}" for item in items)


def _parse_items_text(items_text: str) -> List[Dict]:
    """Parse semicolon-separated item records into item dictionaries.

    Args:
        items_text: Semicolon-separated text formatted as item_name|quantity.

    Returns:
        List of item dictionaries with item_name, quantity, and unit_price.
    """
    if "|" not in items_text:
        return _extract_requested_items(items_text)

    items = []
    for record in items_text.split(";"):
        if not record.strip():
            continue
        item_name, quantity_text = [part.strip() for part in record.split("|", 1)]
        items.append(
            {
                "item_name": item_name,
                "quantity": int(quantity_text),
                "unit_price": _unit_price(item_name),
            }
        )
    return items


@tool
def inventory_decision_report(request_text: str, request_date: str) -> Dict:
    """Return deterministic inventory status and fulfillment blockers for a request.

    The fulfillment blockers are intentionally explicit: when stock is short,
    the request is blocked if the item quantity is greater than 1200 or if the
    supplier delivery date would miss the customer's requested deadline.

    Args:
        request_text: Full customer request text.
        request_date: Date to check inventory in YYYY-MM-DD format.

    Returns:
        Dictionary with requested items, stock status, blockers, and reorder data.
    """
    items = _extract_requested_items(request_text)
    deadline = _extract_deadline(request_text)
    inventory_snapshot_data = get_all_inventory(request_date)
    item_reports = []
    cannot_fulfill = []
    reorder_records = []
    largest_delivery_date = request_date

    for item in items:
        item_name = item["item_name"]
        quantity = int(item["quantity"])
        stock_df = get_stock_level(item_name, request_date)
        stock = int(stock_df["current_stock"].iloc[0])
        missing = max(0, quantity - stock)
        delivery_date = get_supplier_delivery_date(request_date, missing) if missing else request_date
        blocker_reason = ""

        if missing:
            largest_delivery_date = max(largest_delivery_date, delivery_date)
            if quantity > 1200:
                blocker_reason = "Requested quantity is greater than the 1200-unit fulfillment limit."
            elif deadline and delivery_date > deadline:
                blocker_reason = "Supplier delivery would arrive after the customer deadline."

            if blocker_reason:
                cannot_fulfill.append(item_name)
            else:
                reorder_price = round(missing * item["unit_price"] * 0.60, 2)
                reorder_records.append(f"{item_name}|{missing}|{reorder_price}")

        item_reports.append(
            {
                "item_name": item_name,
                "quantity": quantity,
                "stock": stock,
                "missing": missing,
                "delivery_date": delivery_date,
                "blocker_reason": blocker_reason,
            }
        )

    return {
        "as_of_date": request_date,
        "deadline": deadline,
        "inventory_items_available": len(inventory_snapshot_data),
        "items": item_reports,
        "items_text": _format_items_text(items),
        "cannot_fulfill": cannot_fulfill,
        "can_fulfill": bool(items) and not cannot_fulfill,
        "reorder_plan_text": "; ".join(reorder_records),
        "largest_delivery_date": largest_delivery_date,
    }


@tool
def quote_request_report(request_text: str, job: str, event: str) -> Dict:
    """Return deterministic quote data and historical context for a request.

    Args:
        request_text: Full customer request text.
        job: Customer job or organization context from the sample row.
        event: Customer event context from the sample row.

    Returns:
        Dictionary containing requested items, quote totals, and quote history.
    """
    items = _extract_requested_items(request_text)
    quote = _build_quote(items)
    history_terms = [job, event] + [item["item_name"] for item in items[:2]]
    matches = search_quote_history([term for term in history_terms if term], limit=3)
    history_context = (
        "; ".join(
            f"${match['total_amount']:.2f} for {match['order_size']} {match['event_type']}"
            for match in matches
        )
        if matches
        else "No close historical quote found."
    )
    return {
        "items": items,
        "items_text": _format_items_text(items),
        "subtotal": quote["subtotal"],
        "total_units": quote["total_units"],
        "discount_rate": quote["discount_rate"],
        "quote_total": quote["quote_total"],
        "history_context": history_context,
    }


@tool
def sales_activity_report(
    items_text: str,
    reorder_plan_text: str,
    subtotal: float,
    quote_total: float,
    as_of_date: str,
) -> Dict:
    """Record needed stock orders and customer sales, then return financial status.

    Args:
        items_text: Semicolon-separated item records formatted as item_name|quantity.
        reorder_plan_text: Semicolon-separated records formatted as item_name|quantity|price.
        subtotal: Pre-discount quote subtotal used to allocate sale value by item.
        quote_total: Final customer quote total after discounts.
        as_of_date: Date for transactions and financial reporting in YYYY-MM-DD format.

    Returns:
        Dictionary with recorded transactions, cash balance, and financial status.
    """
    transactions = []
    for record in reorder_plan_text.split(";"):
        if not record.strip():
            continue
        record_parts = [part.strip() for part in record.split("|", 2)]
        if len(record_parts) != 3:
            continue
        item_name, quantity_text, price_text = record_parts
        quantity = int(quantity_text)
        price = float(price_text)
        expected_reorder_price = round(quantity * _unit_price(item_name) * 0.60, 2)
        if round(price, 2) != expected_reorder_price:
            continue
        transaction_id = create_transaction(
            item_name,
            "stock_orders",
            quantity,
            price,
            as_of_date,
        )
        transactions.append(
            {
                "transaction_id": transaction_id,
                "transaction_type": "stock_orders",
                "item_name": item_name,
            }
        )

    for item in _parse_items_text(items_text):
        item_share = (item["quantity"] * item["unit_price"]) / subtotal if subtotal else 0
        sale_price = round(quote_total * item_share, 2)
        transaction_id = create_transaction(
            item["item_name"],
            "sales",
            item["quantity"],
            sale_price,
            as_of_date,
        )
        transactions.append(
            {
                "transaction_id": transaction_id,
                "transaction_type": "sales",
                "item_name": item["item_name"],
            }
        )

    cash_balance = get_cash_balance(as_of_date)
    report = generate_financial_report(as_of_date)
    return {
        "transactions": transactions,
        "transactions_recorded": len(transactions),
        "cash_balance": float(cash_balance),
        "inventory_value": float(report["inventory_value"]),
        "total_assets": float(report["total_assets"]),
    }


class PaperCompanySystem:
    """Thin runner that delegates each customer request to the orchestrator agent.

    Args:
        orchestrator_agent: CodeAgent configured with managed worker agents.

    Returns:
        PaperCompanySystem instance used by the test scenario runner.
    """

    def __init__(self, orchestrator_agent: CodeAgent):
        """Store the orchestrator agent for later request handling.

        Args:
            orchestrator_agent: CodeAgent that can call managed worker agents.

        Returns:
            None.
        """
        self.orchestrator_agent = orchestrator_agent

    def handle_request(self, request_text: str, request_date: str, job: str, event: str) -> Dict:
        """Run the orchestrator on one customer request and normalize its answer.

        Args:
            request_text: Full customer request text.
            request_date: Request date in YYYY-MM-DD format.
            job: Customer job or organization context.
            event: Customer event context.

        Returns:
            Dictionary with fulfilled, quote_total, response, reason, items, and
            transactions_recorded fields.
        """
        task = self._build_orchestrator_task(request_text, request_date, job, event)
        result = self.orchestrator_agent.run(task)
        return self._normalize_result(result)

    def _build_orchestrator_task(self, request_text: str, request_date: str, job: str, event: str) -> str:
        """Build the task prompt that requires worker-agent delegation.

        Args:
            request_text: Full customer request text.
            request_date: Request date in YYYY-MM-DD format.
            job: Customer job or organization context.
            event: Customer event context.

        Returns:
            Prompt string for the orchestrator CodeAgent.
        """
        return (
            "You are orchestrator_agent for a paper supply company. You must manage this request by "
            "delegating to your managed worker agents. Do not invent inventory, quote, or transaction "
            "results yourself.\n\n"
            "Required workflow:\n"
            "1. Call inventory_agent exactly once. Pass the exact request_text and request_date below "
            "through additional_args, and ask it to return RAW_RESULT only from inventory_decision_report.\n"
            "2. Call quoting_agent exactly once. Pass the exact request_text, job, and event below "
            "through additional_args, and ask it to return RAW_RESULT only from quote_request_report. "
            "This quoting step is required even when inventory cannot fulfill the order.\n"
            "3. Read only the Python dictionaries after RAW_RESULT. Ignore any other prose. If the "
            "inventory dictionary says can_fulfill is true, call sales_agent exactly once. Pass items_text, "
            "reorder_plan_text, subtotal, quote_total, and as_of_date through additional_args from the "
            "worker dictionaries. Pass reorder_plan_text exactly as returned by inventory_agent; if you "
            "cannot find it, pass an empty string and never invent reorder records. If can_fulfill is "
            "false, do not call sales_agent.\n"
            "4. Finish with final_answer containing only a Python dict with exactly these keys: "
            "fulfilled, quote_total, response, reason, items, transactions_recorded.\n\n"
            "Required parsing code:\n"
            "import ast\n"
            "inventory_data = ast.literal_eval(str(inventory_result).split('RAW_RESULT:', 1)[1].strip())\n"
            "quote_data = ast.literal_eval(str(quoting_result).split('RAW_RESULT:', 1)[1].strip())\n"
            "Do not index inventory_result, quoting_result, or sales_result directly because managed agents "
            "return strings.\n\n"
            "Managed-agent call pattern:\n"
            "inventory_agent(task='Return RAW_RESULT only from inventory_decision_report.', "
            "additional_args={'request_text': request_text, 'request_date': request_date})\n"
            "quoting_agent(task='Return RAW_RESULT only from quote_request_report.', "
            "additional_args={'request_text': request_text, 'job': job, 'event': event})\n"
            "sales_agent(task='Return RAW_RESULT only from sales_activity_report.', "
            "additional_args={'items_text': items_text, 'reorder_plan_text': reorder_plan_text, "
            "'subtotal': subtotal, 'quote_total': quote_total, 'as_of_date': request_date})\n\n"
            "Response rules:\n"
            "- fulfilled must be true when inventory can fulfill the request and sales recorded one or "
            "more transactions.\n"
            "- fulfilled must be false when inventory cannot fulfill the request; in that case "
            "transactions_recorded must be 0.\n"
            "- inventory_data['can_fulfill'] is the sole fulfillment decision. Do not reject the order "
            "because the original customer text mentions non-catalog items that are absent from the worker "
            "dictionaries.\n"
            "- quote_total must be a number from the quoting worker. It must never be None, null, or omitted.\n"
            "- response must be customer-facing and should mention the quote, discount when applicable, "
            "delivery date when fulfilled, or the reason fulfillment is blocked.\n"
            "- reason should briefly explain the decision.\n"
            "- items should be the requested items from the worker reports.\n"
            "- transactions_recorded should be the sales worker count, or 0 if not fulfilled.\n\n"
            f"request_text: {request_text}\n"
            f"request_date: {request_date}\n"
            f"job: {job}\n"
            f"event: {event}"
        )

    def _normalize_result(self, result) -> Dict:
        """Parse and validate the orchestrator's final answer.

        Args:
            result: Raw final answer returned by orchestrator_agent.run.

        Returns:
            Normalized result dictionary for test_results.csv.
        """
        if isinstance(result, dict):
            parsed_result = result
        else:
            result_text = str(result)
            match = re.search(r"\{.*\}", result_text, re.DOTALL)
            if not match:
                raise ValueError(f"orchestrator_agent did not return a parseable dictionary: {result_text}")
            dict_text = match.group(0)
            try:
                parsed_result = ast.literal_eval(dict_text)
            except (SyntaxError, ValueError):
                try:
                    parsed_result = json.loads(dict_text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"orchestrator_agent returned invalid dictionary text: {result_text}") from exc

        if not isinstance(parsed_result, dict):
            raise ValueError(f"orchestrator_agent returned {type(parsed_result).__name__}, expected dict")

        required_keys = {"fulfilled", "quote_total", "response", "reason", "items", "transactions_recorded"}
        missing_keys = required_keys - set(parsed_result)
        if missing_keys:
            raise ValueError(f"orchestrator_agent response is missing required keys: {sorted(missing_keys)}")

        if parsed_result["quote_total"] is None:
            raise ValueError("orchestrator_agent returned quote_total=None; quoting_agent must provide a numeric quote")
        try:
            quote_total = float(parsed_result["quote_total"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"orchestrator_agent returned non-numeric quote_total: {parsed_result['quote_total']}"
            ) from exc
        fulfilled = self._coerce_bool(parsed_result["fulfilled"])
        transactions_recorded = int(parsed_result["transactions_recorded"])
        if fulfilled and transactions_recorded <= 0:
            raise ValueError("orchestrator_agent marked fulfilled=True without recorded sales transactions")
        if not fulfilled and transactions_recorded > 0:
            raise ValueError("orchestrator_agent recorded sales transactions but marked fulfilled=False")

        return {
            "fulfilled": fulfilled,
            "quote_total": quote_total,
            "response": str(parsed_result["response"]),
            "reason": str(parsed_result["reason"]),
            "items": parsed_result["items"],
            "transactions_recorded": transactions_recorded,
        }

    def _coerce_bool(self, value) -> bool:
        """Convert orchestrator truth values into a real boolean.

        Args:
            value: Boolean-like value from the orchestrator output.

        Returns:
            Boolean representation of the value.
        """
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1"}:
                return True
            if normalized in {"false", "no", "0"}:
                return False
        raise ValueError(f"orchestrator_agent returned invalid fulfilled value: {value}")


def _configure_worker_handoff(worker_agent: ToolCallingAgent) -> None:
    """Make a worker return a compact raw result when called by the orchestrator.

    Args:
        worker_agent: Worker agent that the orchestrator will call as a managed agent.

    Returns:
        None.
    """
    worker_agent.prompt_templates["managed_agent"]["task"] = (
        "You are '{{name}}' and are being called by orchestrator_agent.\n"
        "Use the variables supplied in additional_args exactly as given. Do not rewrite, summarize, "
        "or infer replacements for them.\n"
        "Complete exactly the manager task below. Return final_answer as one line beginning with "
        "RAW_RESULT: followed by the exact Python dictionary returned by your tool. Do not add prose.\n\n"
        "Manager task:\n"
        "{{task}}"
    )
    worker_agent.prompt_templates["managed_agent"]["report"] = "{{final_answer}}"


def build_multi_agent_system() -> PaperCompanySystem:
    """Create the worker agents and the managed-agent orchestrator.

    Args:
        None.

    Returns:
        PaperCompanySystem containing a CodeAgent orchestrator.
    """
    inventory_agent = ToolCallingAgent(
        tools=[inventory_decision_report],
        model=model,
        name="inventory_agent",
        description="Uses inventory_decision_report to check requested items, stock, supplier timing, and blockers.",
        instructions=(
            "Use inventory_decision_report exactly once with request_text and request_date from additional_args. "
            "Return final_answer as RAW_RESULT: followed by the complete raw dictionary returned by that tool."
        ),
        max_steps=3,
        provide_run_summary=False,
    )
    quoting_agent = ToolCallingAgent(
        tools=[quote_request_report],
        model=model,
        name="quoting_agent",
        description="Uses quote_request_report to compute deterministic quote totals and quote-history context.",
        instructions=(
            "Use quote_request_report exactly once with request_text, job, and event from additional_args. "
            "Return final_answer as RAW_RESULT: followed by the complete raw dictionary returned by that tool."
        ),
        max_steps=3,
        provide_run_summary=False,
    )
    sales_agent = ToolCallingAgent(
        tools=[sales_activity_report],
        model=model,
        name="sales_agent",
        description="Uses sales_activity_report to record approved transactions and return financial status.",
        instructions=(
            "Use sales_activity_report exactly once with items_text, reorder_plan_text, subtotal, quote_total, "
            "and as_of_date from additional_args. Do not create separate transactions outside that report tool. "
            "Return final_answer as RAW_RESULT: followed by the complete raw dictionary returned by that tool."
        ),
        max_steps=3,
        provide_run_summary=False,
    )
    for worker_agent in [inventory_agent, quoting_agent, sales_agent]:
        _configure_worker_handoff(worker_agent)
    orchestrator_agent = CodeAgent(
        tools=[],
        managed_agents=[inventory_agent, quoting_agent, sales_agent],
        model=model,
        name="orchestrator_agent",
        description="Coordinates inventory, quoting, and sales decisions by delegating to worker agents.",
        max_steps=8,
        additional_authorized_imports=["ast"],
    )
    return PaperCompanySystem(orchestrator_agent)


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    """Run the sample quote requests through the multi-agent system.

    Args:
        None.

    Returns:
        List of result dictionaries written to outputs/test_results.csv.
    """
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv(DATA_DIR / "quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############
    paper_company_system = build_multi_agent_system()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")
        starting_cash = current_cash

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response_data = paper_company_system.handle_request(
            request_with_date,
            request_date,
            str(row["job"]),
            str(row["event"]),
        )
        response = response_data["response"]

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "fulfilled": response_data["fulfilled"],
                "quote_total": response_data["quote_total"],
                "cash_changed": current_cash != starting_cash,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(0.05)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv(OUTPUT_DIR / "test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
