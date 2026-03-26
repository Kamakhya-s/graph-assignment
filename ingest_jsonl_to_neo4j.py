import argparse
import glob
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from neo4j import GraphDatabase


DEFAULT_DATA_DIR = r"C:\Users\kamak\Desktop\graph-assignment\sap-o2c-data"


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = "_") -> Dict[str, Any]:
    """
    Neo4j node properties can't be nested maps. Flatten nested objects into *_* keys.
    Example: {"actualGoodsMovementTime": {"hours": 1}} -> {"actualGoodsMovementTime_hours": 1}
    """
    items: Dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def as_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    return str(x)


def classify_record(rec: Dict[str, Any]) -> str:
    # Sales order header
    if "salesOrder" in rec and "salesOrderItem" not in rec and "soldToParty" in rec:
        return "SalesOrder"

    # Sales order item
    if "salesOrderItem" in rec and "requestedQuantity" in rec and "material" in rec:
        return "SalesOrderItem"

    # Sales order schedule line
    if "salesOrderItem" in rec and "scheduleLine" in rec:
        return "SalesOrderScheduleLine"

    # Delivery document header (goods movement/delivery summary)
    if "deliveryDocument" in rec and "deliveryDocumentItem" not in rec and "overallGoodsMovementStatus" in rec:
        return "DeliveryDocument"

    # Delivery document item (actual delivery quantities + references back to SD order)
    if "deliveryDocumentItem" in rec and "referenceSdDocument" in rec and "actualDeliveryQuantity" in rec:
        return "DeliveryDocumentItem"

    # Material master / material availability by plant
    if "product" in rec and "plant" in rec and (
        "availabilityCheckType" in rec or "mrpType" in rec or "profitCenter" in rec
    ):
        return "MaterialPlant"

    # Inventory by storage location
    if "product" in rec and "plant" in rec and "storageLocation" in rec and (
        "physicalInventoryBlockInd" in rec or "dateOfLastPostedCntUnRstrcdStk" in rec
    ):
        return "InventoryAtLocation"

    return "Unknown"


@dataclass
class PreparedRow:
    type_name: str
    row: Dict[str, Any]


def prepare_row(type_name: str, rec: Dict[str, Any]) -> Optional[PreparedRow]:
    # Flatten nested maps first (e.g., actualGoodsMovementTime)
    flat = flatten_dict(rec)

    # Ensure key fields are strings so ids are stable across runs.
    for k in list(flat.keys()):
        # Keep None, but stringify everything else (safe for property comparisons).
        if flat[k] is not None and not isinstance(flat[k], (str, int, float, bool)):
            # If it's a list or other weird type, keep as-is (Neo4j can store lists of primitives).
            pass

    if type_name == "SalesOrder":
        so_id = as_str(rec.get("salesOrder"))
        if not so_id:
            return None
        flat["id"] = so_id
        return PreparedRow(type_name, flat)

    if type_name == "SalesOrderItem":
        so = as_str(rec.get("salesOrder"))
        soi = as_str(rec.get("salesOrderItem"))
        mat = as_str(rec.get("material"))
        if not so or not soi or not mat:
            return None
        flat["id"] = f"{so}|{soi}"
        # Normalize some key strings used in Cypher relationship ids
        flat["material"] = mat
        flat["salesOrder"] = so
        flat["salesOrderItem"] = soi
        flat["productionPlant"] = as_str(rec.get("productionPlant"))
        flat["storageLocation"] = as_str(rec.get("storageLocation"))
        return PreparedRow(type_name, flat)

    if type_name == "SalesOrderScheduleLine":
        so = as_str(rec.get("salesOrder"))
        soi = as_str(rec.get("salesOrderItem"))
        sl = as_str(rec.get("scheduleLine"))
        if not so or not soi or not sl:
            return None
        flat["id"] = f"{so}|{soi}|{sl}"
        flat["salesOrder"] = so
        flat["salesOrderItem"] = soi
        return PreparedRow(type_name, flat)

    if type_name == "DeliveryDocument":
        dd = as_str(rec.get("deliveryDocument"))
        if not dd:
            return None
        flat["id"] = dd
        return PreparedRow(type_name, flat)

    if type_name == "DeliveryDocumentItem":
        dd = as_str(rec.get("deliveryDocument"))
        ddi = as_str(rec.get("deliveryDocumentItem"))
        ref_so = as_str(rec.get("referenceSdDocument"))
        ref_soi = as_str(rec.get("referenceSdDocumentItem"))
        if not dd or not ddi or not ref_so or not ref_soi:
            return None
        flat["id"] = f"{dd}|{ddi}"
        flat["deliveryDocument"] = dd
        flat["deliveryDocumentItem"] = ddi
        flat["referenceSdDocument"] = ref_so
        flat["referenceSdDocumentItem"] = ref_soi
        flat["plant"] = as_str(rec.get("plant"))
        flat["storageLocation"] = as_str(rec.get("storageLocation"))
        # Precompute for relationship convenience
        flat["referenceSalesOrderItemId"] = f"{ref_so}|{ref_soi}"
        return PreparedRow(type_name, flat)

    if type_name == "MaterialPlant":
        product = as_str(rec.get("product"))
        plant = as_str(rec.get("plant"))
        if not product or not plant:
            return None
        flat["id"] = product  # Material canonical id
        flat["materialInPlantId"] = f"{product}|{plant}"
        flat["plant"] = plant
        return PreparedRow(type_name, flat)

    if type_name == "InventoryAtLocation":
        product = as_str(rec.get("product"))
        plant = as_str(rec.get("plant"))
        storage = as_str(rec.get("storageLocation"))
        if not product or not plant or not storage:
            return None
        flat["id"] = f"{product}|{plant}|{storage}"  # InventoryAtLocation id
        flat["plant"] = plant
        flat["storageLocation"] = storage
        flat["materialId"] = product
        flat["storageLocationId"] = f"{plant}|{storage}"
        return PreparedRow(type_name, flat)

    return None


def chunked(iterable: Iterable[Any], size: int) -> Iterable[List[Any]]:
    buf: List[Any] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def ensure_constraints(driver) -> None:
    constraints = [
        "CREATE CONSTRAINT so_id IF NOT EXISTS FOR (n:SalesOrder) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT soi_id IF NOT EXISTS FOR (n:SalesOrderItem) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT sol_id IF NOT EXISTS FOR (n:SalesOrderScheduleLine) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT dd_id IF NOT EXISTS FOR (n:DeliveryDocument) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT ddi_id IF NOT EXISTS FOR (n:DeliveryDocumentItem) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT m_id IF NOT EXISTS FOR (n:Material) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT plant_id IF NOT EXISTS FOR (n:Plant) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT sl_id IF NOT EXISTS FOR (n:StorageLocation) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT mip_id IF NOT EXISTS FOR (n:MaterialInPlant) REQUIRE n.id IS UNIQUE",
        "CREATE CONSTRAINT inv_id IF NOT EXISTS FOR (n:InventoryAtLocation) REQUIRE n.id IS UNIQUE",
    ]
    with driver.session() as session:
        for c in constraints:
            session.run(c).consume()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder containing *.jsonl files")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI"), help="e.g. neo4j+s://xxxxx.databases.neo4j.io")
    parser.add_argument("--neo4j-username", default=os.getenv("NEO4J_USERNAME"), help="Neo4j username (Aura)")
    parser.add_argument("--neo4j-password", default=os.getenv("NEO4J_PASSWORD"), help="Neo4j password (Aura)")
    parser.add_argument("--batch-size", type=int, default=200, help="Batch size per Cypher UNWIND")
    parser.add_argument("--max-files", type=int, default=0, help="0 = all jsonl files; otherwise limit")
    args = parser.parse_args()

    if not args.neo4j_uri or not args.neo4j_username or not args.neo4j_password:
        raise SystemExit(
            "Missing Neo4j credentials. Provide --neo4j-uri/--neo4j-username/--neo4j-password "
            "or set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD env vars."
        )

    data_dir = args.data_dir
    if not os.path.isdir(data_dir):
        raise SystemExit(f"--data-dir does not exist: {data_dir}")

    jsonl_paths = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")))
    if args.max_files and args.max_files > 0:
        jsonl_paths = jsonl_paths[: args.max_files]
    if not jsonl_paths:
        raise SystemExit(f"No *.jsonl files found in {data_dir}")

    print(f"Found {len(jsonl_paths)} jsonl part files in {data_dir}")

    driver = GraphDatabase.driver(args.neo4j_uri, auth=(args.neo4j_username, args.neo4j_password))
    ensure_constraints(driver)

    # Batch buffers per type
    buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    unknown_counter = 0

    def flush_buffers() -> None:
        with driver.session() as session:
            for type_name, rows in list(buffers.items()):
                if not rows:
                    continue
                if type_name == "SalesOrder":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (so:SalesOrder {id: row.id})
                    SET so += row
                    """
                elif type_name == "SalesOrderItem":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (so:SalesOrder {id: row.salesOrder})
                    MERGE (soi:SalesOrderItem {id: row.id})
                    SET soi += row
                    MERGE (so)-[:HAS_ITEM]->(soi)

                    MERGE (m:Material {id: row.material})
                    MERGE (soi)-[:CONTAINS_MATERIAL]->(m)

                    MERGE (pl:Plant {id: row.productionPlant})
                    MERGE (soi)-[:PRODUCTION_PLANT]->(pl)

                    MERGE (sl:StorageLocation {id: row.productionPlant + '|' + row.storageLocation})
                    MERGE (soi)-[:STORED_AT]->(sl)
                    """
                elif type_name == "SalesOrderScheduleLine":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (soi:SalesOrderItem {id: row.salesOrder + '|' + row.salesOrderItem})
                    MERGE (sol:SalesOrderScheduleLine {id: row.id})
                    SET sol += row
                    MERGE (soi)-[:HAS_SCHEDULE_LINE]->(sol)
                    """
                elif type_name == "DeliveryDocument":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (dd:DeliveryDocument {id: row.id})
                    SET dd += row
                    """
                elif type_name == "DeliveryDocumentItem":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (dd:DeliveryDocument {id: row.deliveryDocument})
                    MERGE (ddi:DeliveryDocumentItem {id: row.id})
                    SET ddi += row
                    MERGE (dd)-[:HAS_ITEM]->(ddi)

                    MERGE (so:SalesOrder {id: row.referenceSdDocument})
                    MERGE (soi:SalesOrderItem {id: row.referenceSalesOrderItemId})
                    MERGE (so)-[:HAS_DELIVERY_ITEM]->(ddi)
                    MERGE (soi)-[:DELIVERED_IN]->(ddi)

                    MERGE (pl:Plant {id: row.plant})
                    MERGE (sl:StorageLocation {id: row.plant + '|' + row.storageLocation})
                    MERGE (ddi)-[:FULFILLED_AT]->(sl)
                    MERGE (ddi)-[:FULFILLED_FROM_PLANT]->(pl)
                    """
                elif type_name == "MaterialPlant":
                    # Material canonical node + a material-in-plant detail node
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (m:Material {id: row.id})
                    MERGE (pl:Plant {id: row.plant})

                    MERGE (mip:MaterialInPlant {id: row.materialInPlantId})
                    SET mip += row

                    MERGE (m)-[:HAS_MATERIAL_PLANT]->(mip)
                    MERGE (mip)-[:IN_PLANT]->(pl)
                    """
                elif type_name == "InventoryAtLocation":
                    cypher = """
                    UNWIND $rows AS row
                    MERGE (m:Material {id: row.materialId})
                    MERGE (pl:Plant {id: row.plant})
                    MERGE (sl:StorageLocation {id: row.storageLocationId})

                    MERGE (inv:InventoryAtLocation {id: row.id})
                    SET inv += row

                    MERGE (m)-[:HAS_INVENTORY_AT]->(inv)
                    MERGE (inv)-[:LOCATED_AT]->(sl)
                    MERGE (inv)-[:FOR_PLANT]->(pl)
                    """
                else:
                    # Unknown types are ignored in this ingestion script.
                    buffers[type_name] = []
                    continue

                session.run(cypher, rows=rows).consume()
                buffers[type_name] = []

    for path in jsonl_paths:
        print(f"Ingesting: {os.path.basename(path)}")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                type_name = classify_record(rec)
                prepared = prepare_row(type_name, rec)
                if prepared is None:
                    continue
                if type_name == "Unknown":
                    unknown_counter += 1
                    if unknown_counter <= 10:
                        print(f"Skipping Unknown record shape; example keys: {list(rec.keys())[:20]}")
                    continue

                buffers[type_name].append(prepared.row)
                total_buffered = sum(len(v) for v in buffers.values())
                if total_buffered >= args.batch_size:
                    flush_buffers()

    # Final flush
    flush_buffers()
    driver.close()
    print("Ingestion complete.")


if __name__ == "__main__":
    main()

