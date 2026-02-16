import React, { useState } from 'react';
import Button from './ui/Button';
import Card from './ui/Card';
import Input from './ui/Input';

const AttributesForm = ({
  questions,
  skuQuestions,
  isBrandedFlow,
  onComplete
}) => {
  const [answers, setAnswers] = useState({});
  const [skuAnswers, setSkuAnswers] = useState({});
  const [customization, setCustomization] = useState("");
  const [step, setStep] = useState(isBrandedFlow ? 'sku' : 'critical');
  const [collectedSpecs, setCollectedSpecs] = useState("");

  // --- Handlers for Critical Questions ---
  const handleAnswerChange = (idx, value) => {
    setAnswers(prev => ({ ...prev, [idx]: value }));
  };

  const handleCriticalSubmit = (e) => {
    e.preventDefault();
    if (questions.some((_, i) => !answers[i])) {
      alert("Please answer all questions.");
      return;
    }
    const formatted = questions.map((q, i) => {
        const key = q.split('(')[0].replace("What is the", "").trim();
        return `${key}: ${answers[i]}`;
    }).join(", ");

    setCollectedSpecs(formatted);
    setStep('customization');
  };

  // --- Handlers for SKU Questions ---
  const handleSkuOptionChange = (specName, value) => {
    setSkuAnswers(prev => ({
      ...prev,
      [specName]: { ...prev[specName], choice: value, other: prev[specName]?.other || '' }
    }));
  };

  const handleSkuSubmit = (e) => {
    e.preventDefault();
    const missing = skuQuestions.some(q => {
        const ans = skuAnswers[q.spec_name];
        if (!ans || !ans.choice) return true;
        if (ans.choice === 'Other' && !ans.other) return true;
        return false;
    });

    if (missing) {
      alert("Please answer all specifications.");
      return;
    }

    const formatted = skuQuestions.map(q => {
        const ans = skuAnswers[q.spec_name];
        const val = ans.choice === 'Other' ? ans.other : ans.choice;
        return `${q.spec_name}: ${val}`;
    }).join(", ");

    setCollectedSpecs(formatted);
    setStep('customization');
  };

  // --- Customization ---
  const handleCustomizationSubmit = (e) => {
    e.preventDefault();
    onComplete(collectedSpecs, customization || null);
  };

  // --- Render ---

  if (step === 'critical') {
      if (!questions || questions.length === 0) {
          // Auto skip if no questions
          // We need a way to trigger this immediately.
          // Effect? Or just render Customization directly?
          // Since render functions can't switch state easily mid-render without effects,
          // Let's return Customization view but with empty collectedSpecs if it wasn't set.
          // Actually, if criticalQuestions is empty, App.jsx might handle it, or we handle it here.
          // Let's assume passed questions is empty array -> go to customization.
          return (
            <div className="max-w-xl mx-auto">
                <Card>
                    <h2 className="text-xl font-bold mb-4">Customization & Upgrades</h2>
                     <p className="text-gray-600 mb-4">Do you offer any customizations for this product?</p>
                    <form onSubmit={(e) => { e.preventDefault(); onComplete("", customization || null); }}>
                        <textarea
                            className="w-full border border-gray-300 rounded-md p-3 focus:ring-2 focus:ring-blue-500 focus:outline-none min-h-[120px]"
                            placeholder="e.g. Custom logo branding, specific color options..."
                            value={customization}
                            onChange={(e) => setCustomization(e.target.value)}
                        />
                         <div className="flex gap-4 mt-6">
                            <Button type="submit" className="flex-1">
                                {customization ? "Save & Generate" : "Skip & Generate"}
                            </Button>
                        </div>
                    </form>
                </Card>
            </div>
          );
      }

    return (
      <div className="max-w-xl mx-auto">
        <Card>
          <h2 className="text-xl font-bold mb-4">Critical Attributes</h2>
          <p className="text-gray-600 mb-6">Please provide the following details to generate an accurate listing.</p>
          <form onSubmit={handleCriticalSubmit} className="space-y-4">
            {questions.map((q, i) => (
              <Input
                key={i}
                label={q}
                value={answers[i] || ''}
                onChange={(e) => handleAnswerChange(i, e.target.value)}
                required
              />
            ))}
            <Button type="submit" className="w-full mt-4">Next: Customization</Button>
          </form>
        </Card>
      </div>
    );
  }

  if (step === 'sku') {
      if (!skuQuestions || skuQuestions.length === 0) {
           return (
            <div className="max-w-xl mx-auto">
                <Card>
                    <h2 className="text-xl font-bold mb-4">Customization & Upgrades</h2>
                    <form onSubmit={(e) => { e.preventDefault(); onComplete("", customization || null); }}>
                        <textarea
                            className="w-full border border-gray-300 rounded-md p-3 focus:ring-2 focus:ring-blue-500 focus:outline-none min-h-[120px]"
                            value={customization}
                            onChange={(e) => setCustomization(e.target.value)}
                        />
                         <div className="flex gap-4 mt-6">
                            <Button type="submit" className="flex-1">Generate</Button>
                        </div>
                    </form>
                </Card>
            </div>
          );
      }

     return (
      <div className="max-w-xl mx-auto">
        <Card>
          <h2 className="text-xl font-bold mb-4">Identify Product Variant</h2>
          <p className="text-gray-600 mb-6">Help us identify the exact SKU.</p>
          <form onSubmit={handleSkuSubmit} className="space-y-6">
            {skuQuestions.map((q, i) => (
              <div key={i} className="space-y-2">
                <label className="font-medium text-gray-700 block">{q.description}</label>
                <div className="grid grid-cols-2 gap-2">
                    {q.options.map(opt => (
                        <label key={opt} className={`
                            border rounded-md p-3 cursor-pointer text-sm text-center transition-colors
                            ${skuAnswers[q.spec_name]?.choice === opt ? 'bg-blue-50 border-blue-500 text-blue-700' : 'hover:bg-gray-50'}
                        `}>
                            <input
                                type="radio"
                                name={q.spec_name}
                                value={opt}
                                checked={skuAnswers[q.spec_name]?.choice === opt}
                                onChange={() => handleSkuOptionChange(q.spec_name, opt)}
                                className="sr-only"
                            />
                            {opt}
                        </label>
                    ))}
                    <label className={`
                        border rounded-md p-3 cursor-pointer text-sm text-center transition-colors
                        ${skuAnswers[q.spec_name]?.choice === 'Other' ? 'bg-blue-50 border-blue-500 text-blue-700' : 'hover:bg-gray-50'}
                    `}>
                        <input
                            type="radio"
                            name={q.spec_name}
                            value="Other"
                            checked={skuAnswers[q.spec_name]?.choice === 'Other'}
                            onChange={() => handleSkuOptionChange(q.spec_name, 'Other')}
                            className="sr-only"
                        />
                        Other
                    </label>
                </div>
                 {skuAnswers[q.spec_name]?.choice === 'Other' && (
                     <input
                        type="text"
                        className="w-full px-3 py-2 border rounded-md mt-2 text-sm"
                        placeholder="Enter value"
                        value={skuAnswers[q.spec_name]?.other || ''}
                        onChange={(e) => setSkuAnswers(prev => ({
                            ...prev,
                            [q.spec_name]: { ...prev[q.spec_name], other: e.target.value }
                        }))}
                     />
                 )}
              </div>
            ))}
            <Button type="submit" className="w-full">Next: Customization</Button>
          </form>
        </Card>
      </div>
    );
  }

  // Customization Step (Default if no questions or after questions)
  return (
    <div className="max-w-xl mx-auto">
        <Card>
            <h2 className="text-xl font-bold mb-4">Customization & Upgrades</h2>
            <p className="text-gray-600 mb-4">Do you offer any customizations for this product?</p>
            <form onSubmit={handleCustomizationSubmit}>
                <textarea
                    className="w-full border border-gray-300 rounded-md p-3 focus:ring-2 focus:ring-blue-500 focus:outline-none min-h-[120px]"
                    placeholder="e.g. Custom logo branding, specific color options..."
                    value={customization}
                    onChange={(e) => setCustomization(e.target.value)}
                />
                <div className="flex gap-4 mt-6">
                    <Button type="submit" className="flex-1">
                        {customization ? "Save & Generate" : "Skip & Generate"}
                    </Button>
                </div>
            </form>
        </Card>
    </div>
  );
};

export default AttributesForm;
