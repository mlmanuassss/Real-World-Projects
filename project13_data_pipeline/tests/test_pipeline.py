
import duckdb, pandas as pd
from pipeline import check_raw, transform, load, COLS

def frame(n=30, **over):
    d = pd.DataFrame({"complaint_id": range(n), "date_received": "03/01/2016",
                      "product": "Mortgage", "issue": "x", "company": "c",
                      "state": "NY",
                      "consumer_complaint_narrative": [f"a real complaint {i} " * 3
                                                       for i in range(n)]})
    return d.assign(**over)

def test_renamed_column_is_caught():
    bad = check_raw(frame().rename(columns={"product": "Product"}), None)
    assert not bad[0]["ok"]

def test_repeated_text_and_ids_are_removed():
    d = pd.concat([frame(5), frame(5)], ignore_index=True)
    clean, rej = transform(d)
    assert len(clean) == 5 and len(rej) == 5

def test_empty_narrative_is_rejected():
    d = frame(5, consumer_complaint_narrative="")
    clean, rej = transform(d)
    assert len(clean) == 0 and (rej.reason == "no real narrative").all()

def test_load_twice_gives_the_same_table():
    con = duckdb.connect()
    con.execute("CREATE TABLE complaints (complaint_id BIGINT PRIMARY KEY, "
                "date TIMESTAMP, product VARCHAR, issue VARCHAR, company VARCHAR, "
                "state VARCHAR, text VARCHAR)")
    clean, _ = transform(frame(10))
    load(con, clean)
    added = load(con, clean)
    assert added == 0
    assert con.execute("SELECT COUNT(*) FROM complaints").fetchall()[0][0] == 10
