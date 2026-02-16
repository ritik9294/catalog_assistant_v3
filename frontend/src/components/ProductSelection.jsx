import React, { useState } from 'react';
import Button from './ui/Button';
import Card from './ui/Card';

const ProductSelection = ({ products, onProductsSelected, onNotFound }) => {
  // Initialize all to selected by default
  const [selectedProducts, setSelectedProducts] = useState(
    products.reduce((acc, product) => {
      acc[product.product_name] = true;
      return acc;
    }, {})
  );

  const toggleProduct = (name) => {
    setSelectedProducts(prev => ({
      ...prev,
      [name]: !prev[name]
    }));
  };

  const handleProcess = () => {
    const selectedList = products.filter(p => selectedProducts[p.product_name]);
    onProductsSelected(selectedList);
  };

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div className="text-center">
        <h2 className="text-2xl font-bold text-gray-800">Products Detected</h2>
        <p className="text-gray-600">Select the products you want to catalogue.</p>
      </div>

      <Card>
        <div className="space-y-4">
          <div className="flex justify-end">
            <button
              onClick={() => setSelectedProducts({})}
              className="text-sm text-blue-600 hover:underline"
            >
              Deselect All
            </button>
          </div>

          <div className="space-y-2">
            {products.map((product, index) => (
              <label
                key={index}
                className="flex items-center p-3 border rounded-lg hover:bg-gray-50 cursor-pointer transition-colors"
              >
                <input
                  type="checkbox"
                  className="h-5 w-5 text-blue-600 rounded border-gray-300 focus:ring-blue-500"
                  checked={!!selectedProducts[product.product_name]}
                  onChange={() => toggleProduct(product.product_name)}
                />
                <div className="ml-3">
                  <span className="block font-medium text-gray-900">{product.product_name}</span>
                  {product.is_branded && (
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800 mt-1">
                      Branded: {product.brand_name}
                    </span>
                  )}
                </div>
              </label>
            ))}
          </div>
        </div>
      </Card>

      <div className="flex flex-col sm:flex-row gap-4 justify-center pt-4">
        <Button
          onClick={handleProcess}
          disabled={!Object.values(selectedProducts).some(v => v)}
          className="w-full sm:w-auto"
        >
          Process Selected
        </Button>
        <Button
          variant="secondary"
          onClick={onNotFound}
          className="w-full sm:w-auto"
        >
          Product Not Listed
        </Button>
      </div>
    </div>
  );
};

export default ProductSelection;
