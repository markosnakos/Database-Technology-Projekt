import math
import random
import time
import xml.etree.ElementTree as ET
import heapq  # For priority queue in k-NN search

class RTreeNode:
    def __init__(self, dimensions, is_leaf=False):
        self.is_leaf = is_leaf
        self.dimensions = dimensions
        self.children = []
        self.mbr = None  # Minimum Bounding Rectangle (or Hyper-Rectangle in n dimensions)

    def calculate_mbr(self):
        if not self.children:
            return
        min_bounds = [min(child.mbr[d] for child in self.children) for d in range(self.dimensions)]
        max_bounds = [max(child.mbr[d + self.dimensions] for child in self.children) for d in range(self.dimensions)]
        self.mbr = min_bounds + max_bounds

    def to_xml(self):
        node_elem = ET.Element("Node")
        node_elem.set("is_leaf", str(self.is_leaf))
        node_elem.set("dimensions", str(self.dimensions))
        if self.is_leaf:
            for child in self.children:
                leaf_elem = ET.Element("Leaf")
                leaf_elem.set("node_id", str(child.node_id))
                coordinates = ", ".join(str(coord) for coord in child.mbr[:self.dimensions])
                leaf_elem.set("coordinates", coordinates)
                node_elem.append(leaf_elem)
        else:
            for child in self.children:
                node_elem.append(child.to_xml())
        return node_elem

class RTreeLeafNode(RTreeNode):
    def __init__(self, node_id, coordinates):
        super().__init__(len(coordinates), is_leaf=True)
        self.node_id = node_id
        self.mbr = coordinates + coordinates  # [min_dim1, ..., min_dimN, max_dim1, ..., max_dimN]

class RTree:
    def __init__(self, dimensions, max_children=4):
        self.root = RTreeNode(dimensions)
        self.dimensions = dimensions
        self.max_children = max_children

    def insert(self, leaf):
        if not self.root.children:
            self.root.children.append(leaf)
            self.root.is_leaf = True
            self.root.calculate_mbr()
        else:
            node = self._choose_leaf(self.root, leaf)
            node.children.append(leaf)
            self._split(node)
            self._adjust_tree(node)

    def _choose_leaf(self, node, leaf):
        if node.is_leaf:
            return node
        else:
            best_child = min(node.children, key=lambda child: self._enlargement(child.mbr, leaf.mbr))
            return self._choose_leaf(best_child, leaf)

    def _enlargement(self, mbr1, mbr2):
        enlarged_mbr = [
            min(mbr1[d], mbr2[d]) for d in range(self.dimensions)
        ] + [
            max(mbr1[d + self.dimensions], mbr2[d + self.dimensions]) for d in range(self.dimensions)
        ]
        return self._volume(enlarged_mbr) - self._volume(mbr1)

    def _volume(self, mbr):
        return math.prod(mbr[d + self.dimensions] - mbr[d] for d in range(self.dimensions))

    def _split(self, node):
        if len(node.children) <= self.max_children:
            node.calculate_mbr()
            return

        half = len(node.children) // 2
        new_node = RTreeNode(self.dimensions, is_leaf=node.is_leaf)
        new_node.children = node.children[half:]
        node.children = node.children[:half]

        node.calculate_mbr()
        new_node.calculate_mbr()

        if node == self.root:
            new_root = RTreeNode(self.dimensions)
            new_root.children = [node, new_node]
            self.root = new_root
        else:
            parent = self._find_parent(self.root, node)
            parent.children.append(new_node)
            self._split(parent)

    def _adjust_tree(self, node):
        while node:
            node.calculate_mbr()
            if node == self.root:
                break
            node = self._find_parent(self.root, node)

    def _find_parent(self, current_node, child_node):
        stack = [current_node]
        while stack:
            node = stack.pop()
            if node.is_leaf or not node.children:
                continue
            for child in node.children:
                if child == child_node:
                    return node
                if not child.is_leaf:
                    stack.append(child)
        return None

    def bulk_load(self, nodes):
        for node in nodes:
            self.insert(node)

    def to_xml(self):
        root_elem = ET.Element('rtree')
        root_elem.extend(self.root.to_xml())
        return root_elem

    def delete(self, node_to_delete):
        leaf_node = self._find_leaf(self.root, node_to_delete)
        if leaf_node:
            leaf_node.children.remove(node_to_delete)
            self._condense_tree(leaf_node)
            if len(self.root.children) == 1 and not self.root.is_leaf:
                self.root = self.root.children[0]  # Adjust the root if necessary

    def _find_leaf(self, current_node, target_node):
        if current_node.is_leaf:
            if target_node in current_node.children:
                return current_node
            else:
                return None
        else:
            for child in current_node.children:
                if self._contains(child.mbr, target_node.mbr):
                    result = self._find_leaf(child, target_node)
                    if result:
                        return result
        return None

    def _contains(self, mbr1, mbr2):
        return all(mbr1[d] <= mbr2[d] and mbr1[d + self.dimensions] >= mbr2[d + self.dimensions] for d in range(self.dimensions))

    def _condense_tree(self, node):
        to_reinsert = []
        while node:
            if len(node.children) < (self.max_children // 2) and node != self.root:
                parent = self._find_parent(self.root, node)
                parent.children.remove(node)
                to_reinsert.extend(node.children)
            else:
                node.calculate_mbr()

            if node == self.root:
                break
            node = self._find_parent(self.root, node)

        for n in to_reinsert:
            self.insert(n)

    def range_query(self, query_mbr):
        result = []
        self._range_query_recursive(self.root, query_mbr, result)
        print(f"Query MBR: {query_mbr}")
        print(f"Found nodes: {[child.node_id for child in result]}")
        return result

    def _range_query_recursive(self, node, query_mbr, result):
        if node.is_leaf:
            for child in node.children:
                if self._overlaps(child.mbr, query_mbr):
                    result.append(child)
        else:
            for child in node.children:
                if self._overlaps(child.mbr, query_mbr):
                    self._range_query_recursive(child, query_mbr, result)

    def _overlaps(self, mbr1, mbr2):
        print(f"Checking overlap between MBR1: {mbr1} and MBR2: {mbr2}")
        return all(mbr1[d] <= mbr2[d + self.dimensions] and mbr1[d + self.dimensions] >= mbr2[d] for d in range(self.dimensions))

    def k_nearest_neighbors(self, query_point, k):
        # Priority queue to store the k nearest neighbors
        heap = []
        self._k_nearest_neighbors_recursive(self.root, query_point, k, heap)
        nearest_neighbors = [heapq.heappop(heap) for _ in range(len(heap))]
        nearest_neighbors.reverse()  # Since heapq is a min-heap, we need to reverse to get closest first
        return nearest_neighbors

    def _k_nearest_neighbors_recursive(self, node, query_point, k, heap):
        if node.is_leaf:
            for child in node.children:
                distance = self._euclidean_distance(child.mbr[:self.dimensions], query_point)
                if len(heap) < k:
                    heapq.heappush(heap, (-distance, child))
                else:
                    if distance < -heap[0][0]:
                        heapq.heapreplace(heap, (-distance, child))
        else:
            for child in node.children:
                if self._intersects(child.mbr, query_point, k, heap):
                    self._k_nearest_neighbors_recursive(child, query_point, k, heap)

    def _euclidean_distance(self, point1, point2):
        return math.sqrt(sum((p1 - p2) ** 2 for p1, p2 in zip(point1, point2)))

    def _intersects(self, mbr, query_point, k, heap):
        # Calculate distance from query point to the closest point in the MBR
        distance = self._distance_to_mbr(mbr, query_point)
        if len(heap) < k or distance < -heap[0][0]:
            return True
        return False

    def _distance_to_mbr(self, mbr, query_point):
        distance = 0
        for i in range(self.dimensions):
            if query_point[i] < mbr[i]:
                distance += (mbr[i] - query_point[i]) ** 2
            elif query_point[i] > mbr[i + self.dimensions]:
                distance += (query_point[i] - mbr[i + self.dimensions]) ** 2
        return math.sqrt(distance)

    def skyline_query(self):
        result = []
        self._skyline_query_recursive(self.root, result)
        # Debugging: Print the final state of the result list
        print("Skyline Query Result:", [node.node_id for node in result])
        return result

    def _skyline_query_recursive(self, node, result):
        if node.is_leaf:
            for child in node.children:
                print(f"Checking node {child.node_id} for skyline")  # Debugging statement
                # Check if the child node should be added to the skyline
                if not any(self._dominates(other.mbr, child.mbr) for other in result):
                    # Remove nodes that are dominated by the current node
                    result = [p for p in result if not self._dominates(child.mbr, p.mbr)]
                    result.append(child)
                    print(f"Node {child.node_id} added to skyline")  # Debugging statement
                else:
                    print(f"Node {child.node_id} is dominated by another node")  # Debugging statement
        else:
            for child in node.children:
                self._skyline_query_recursive(child, result)

    def _dominates(self, mbr1, mbr2):
        """Check if mbr1 dominates mbr2"""
        dominates = all(mbr1[d] <= mbr2[d] for d in range(self.dimensions)) and \
                    any(mbr1[d] < mbr2[d] for d in range(self.dimensions))
        print(f"Checking dominance between MBR1: {mbr1} and MBR2: {mbr2}: {dominates}")  # Debugging statement
        return dominates


def parse_osm_file(file_path, dimensions):
    tree = ET.parse(file_path)
    root = tree.getroot()
    nodes = []
    for node in root.findall('node'):
        node_id = node.get('id')
        lat = float(node.get('lat'))
        lon = float(node.get('lon'))
        extra_dims = [random.uniform(0, 100) for _ in range(dimensions - 2)]
        coordinates = [lat, lon] + extra_dims
        nodes.append(RTreeLeafNode(node_id, coordinates))
    return nodes

def save_nodes_to_blocks(nodes, block_size=32*1024):
    blocks = []
    block = []
    block_size_used = 0
    for node in nodes:
        node_size = len(str(node.node_id)) + 16 + 8 * (len(node.mbr) // 2 - 2)  # Rough size estimate
        if block_size_used + node_size > block_size:
            blocks.append(block)
            block = []
            block_size_used = 0
        block.append(node)
        block_size_used += node_size
    if block:
        blocks.append(block)

    with open('datafile.txt', 'w') as f:
        f.write(f"Total nodes: {len(nodes)}, Total blocks: {len(blocks)}\n")
        for i, block in enumerate(blocks):
            f.write(f"Block {i + 1}:\n")
            for node in block:
                f.write(f"Node ID: {node.node_id}, Coordinates: {node.mbr[:len(node.mbr)//2]}\n")

def prettify(elem, level=0):
    """Add indentation to XML element"""
    indent = "\n" + level * "    "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "    "
        if not elem.tail or not elem.tail.strip():
            elem.tail = indent
        for subelem in elem:
            prettify(subelem, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = indent
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = indent

def save_rtree_to_xml(rtree, filename='indexfile.xml'):
    tree_elem = rtree.to_xml()
    prettify(tree_elem)
    tree_xml = ET.ElementTree(tree_elem)
    tree_xml.write(filename, encoding="utf-8", xml_declaration=True)

def save_query_results_to_file(nodes, filename='query_results.txt'):
    with open(filename, 'w') as f:
        f.write(f"Total nodes in range: {len(nodes)}\n")
        for node in nodes:
            f.write(f"Node ID: {node.node_id}, Coordinates: {node.mbr[:len(node.mbr)//2]}\n")

########################################################################################################################
# Usage example
dimensions = 2  # ρύθμιση αριθμου διαστάσεων του δέντρου (e.g., 4 for lat, lon, random1, random2)
nodes = parse_osm_file('map.osm', dimensions) #σαρωση του open street map αρχειου. και φιλτρατρισμα ωστε να κρατάμε μονο τα nodes
#και τα id, lat, lon
save_nodes_to_blocks(nodes) #δημιουργεια των blocks στο datafile
# Create R-tree and bulk load nodes
#κράτηση χρονου για το bulk loading του R*tree
start_time = time.time()
rtree = RTree(dimensions)
rtree.bulk_load(nodes)
end_time = time.time()
duration = end_time - start_time
print("Time taken for bulk load:", duration, "seconds")
#σώζει το Rtree σε XML αρχειο
save_rtree_to_xml(rtree)

########################################################################################################################
#ADD
# παραδειγμα εισαγωγης καινουργιου στοιχειου στο υπαρχων δεντρο και χρονομετρηση.
start_time = time.time()
new_node = RTreeLeafNode("3", [5.0, 6.0])  # Example new node, οι συντεταγμενες μπορουν να αλλαξουν.
rtree.insert(new_node)
end_time = time.time()
duration = end_time - start_time
print("Time taken for insert:", duration, "seconds")

########################################################################################################################
#Delete
#Η διαγραφη γινεται με τον αροθμο nod που θελουμε να διαγραψουμε. Ετσι ωστε να αποφυγουμε δυσκολιες σε διαφραγες >2 διαστασεων
#Επειδη πανω απο τισ 2 διαστασεις οι αριθμοι ειναι τυχαιοι για να αποφυγουμε να τους ψαχνουμε στο index file.
#επισης μετα δην διαγραφη γινονται προσαρμωσεις στο δεντρο ωστε να διατηρηθει η δομη του.
# Example deletion and timing.
start_time = time.time()
node_to_delete = nodes[0]  # Assuming you want to delete the first node from the original list.
rtree.delete(node_to_delete)
end_time = time.time()
duration = end_time - start_time
print("Time taken for deletion:", duration, "seconds")

########################################################################################################################
#Range query
# Example: Perform a range query and save the results
#προσοχη αλλαγες των αριθμω να γινονται στο δεκαδικω μερος. εκτως και αν προσπαθουμε να δειξουμε και την μηδενικη περιπτωση
#δηλαδη οπου δεν πευτει τιποτα μεσα στο range query.
query_mbr = [38.9739053, 20.0, 39.9490996, 21.9490996]  # Example query range [min_lat, min_lon, max_lat, max_lon]
start_time = time.time()
result_nodes = rtree.range_query(query_mbr)
end_time = time.time()
duration = end_time - start_time
print("Time taken for range query:", duration, "seconds")
print(f"Found {len(result_nodes)} nodes in range.")
save_query_results_to_file(result_nodes)

########################################################################################################################

# Example: Perform a k-nearest neighbors query
# Here, we perform a k-nearest neighbors search for k=3 nearest neighbors to a given point
query_point = [38.9739053, 20.0]  # Example query point
k = 3
start_time = time.time()
nearest_neighbors = rtree.k_nearest_neighbors(query_point, k)
end_time = time.time()
duration = end_time - start_time
print("Time taken for k-nearest neighbors query:", duration, "seconds")
print(f"Found {len(nearest_neighbors)} nearest neighbors.")
for dist, node in nearest_neighbors:
    print(f"Node ID: {node.node_id}, Coordinates: {node.mbr[:len(node.mbr)//2]}, Distance: {-dist}")

########################################################################################################################

# Example: Perform a skyline query
start_time = time.time()
skyline_nodes = rtree.skyline_query()
end_time = time.time()
duration = end_time - start_time
print(f"Skyline nodes: {[node.node_id for node in skyline_nodes]}")
print("Time taken for skyline query:", duration, "seconds")