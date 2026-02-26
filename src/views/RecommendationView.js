export class RecommendationView {
    #placeholder = document.getElementById('recommendationsPlaceholder');
    #results     = document.getElementById('recommendationResults');
    #categoryBars = document.getElementById('categoryBars');
    #topItems    = document.getElementById('topItems');

    render(recommendations) {
        const byCategory = {};
        recommendations.forEach(({ category, score }) => {
            byCategory[category] = Math.max(byCategory[category] ?? 0, score);
        });

        this.#categoryBars.innerHTML = Object.entries(byCategory)
            .sort((a, b) => b[1] - a[1])
            .map(([cat, score]) => `
                <div>
                    <div class="flex justify-between text-xs text-gray-600 mb-1">
                        <span>${cat}</span><span>${(score * 100).toFixed(1)}%</span>
                    </div>
                    <div class="h-2 bg-gray-100 rounded-full">
                        <div class="h-2 bg-indigo-500 rounded-full" style="width:${score * 100}%"></div>
                    </div>
                </div>`)
            .join('');

        this.#topItems.innerHTML = recommendations.slice(0, 5)
            .map(({ item_purchased, category, score }) => `
                <div class="flex justify-between items-center text-sm">
                    <div>
                        <p class="font-medium text-gray-800">${item_purchased}</p>
                        <p class="text-xs text-gray-400">${category}</p>
                    </div>
                    <span class="text-xs font-semibold text-indigo-600">${(score * 100).toFixed(1)}%</span>
                </div>`)
            .join('');

        this.#placeholder.classList.add('hidden');
        this.#results.classList.remove('hidden');
    }
}
