"""Allow ``python -m putratrademl`` to start the gRPC server."""

from putratrademl.shipment.server import main

if __name__ == "__main__":
    main()
