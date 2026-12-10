"""Temporary implementation of the rag.factsheet interface."""


def fact_sheet(filing_id, retriever, chunks_dir):
    return {
        "filing_id": filing_id,
        "retriever": retriever,
        "rows": [{
            "status": "check_by_hand",
            "reason": "Fact sheet generation is pending integration.",
        }],
    }


def fact_sheet_markdown(sheet):
    row, = sheet["rows"]
    return (
        f"# Fact sheet for {sheet['filing_id']}\n\n"
        f"Retriever: {sheet['retriever']}\n\n"
        "| Status | Reason |\n| --- | --- |\n"
        f"| {row['status']} | {row['reason']} |\n"
    )
